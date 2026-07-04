"""Travel and Rest Factors — detect fatigue signals from team schedules."""

import sys
import os
import sqlite3
from datetime import datetime, timedelta, timezone
try:
    from zoneinfo import ZoneInfo
except ImportError:
    # Python 3.8 fallback (we shouldn't hit this on the server)
    from backports.zoneinfo import ZoneInfo  # type: ignore

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import DB_PATH


# ── Venue → IANA timezone (DST handled automatically by ZoneInfo) ─

VENUE_TZ = {
    # Eastern
    "Yankee Stadium":               "America/New_York",
    "Citi Field":                   "America/New_York",
    "Fenway Park":                  "America/New_York",
    "Oriole Park at Camden Yards":  "America/New_York",
    "Rogers Centre":                "America/Toronto",
    "Tropicana Field":              "America/New_York",
    "Citizens Bank Park":           "America/New_York",
    "PNC Park":                     "America/New_York",
    "Nationals Park":               "America/New_York",
    "Truist Park":                  "America/New_York",
    "loanDepot park":               "America/New_York",
    "Progressive Field":            "America/New_York",
    "Comerica Park":                "America/New_York",
    "Great American Ball Park":     "America/New_York",

    # Central
    "Wrigley Field":                "America/Chicago",
    "Guaranteed Rate Field":        "America/Chicago",
    "American Family Field":        "America/Chicago",
    "Target Field":                 "America/Chicago",
    "Busch Stadium":                "America/Chicago",
    "Minute Maid Park":             "America/Chicago",
    "Globe Life Field":             "America/Chicago",
    "Kauffman Stadium":             "America/Chicago",

    # Mountain
    "Coors Field":                  "America/Denver",
    "Chase Field":                  "America/Phoenix",  # AZ doesn't observe DST

    # Pacific
    "Dodger Stadium":               "America/Los_Angeles",
    "Oracle Park":                  "America/Los_Angeles",
    "Petco Park":                   "America/Los_Angeles",
    "Angel Stadium":                "America/Los_Angeles",
    "T-Mobile Park":                "America/Los_Angeles",
    "Oakland Coliseum":             "America/Los_Angeles",
    "Sutter Health Park":           "America/Los_Angeles",  # A's 2025-2027
}

_DEFAULT_TZ = "America/New_York"


# ── helpers ──────────────────────────────────────────────────────────────────

def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _venue_tz(venue_name: str) -> ZoneInfo:
    """Return a ZoneInfo for a venue (handles DST automatically)."""
    return ZoneInfo(VENUE_TZ.get(venue_name or "", _DEFAULT_TZ))


def _venue_offset_hours(venue_name: str, ref_dt: datetime | None = None) -> int:
    """Return the UTC offset (in whole hours) for a venue at a given moment.

    Uses ZoneInfo so DST is honored — UTC-4 in EDT season, UTC-5 in EST.
    Phoenix stays at UTC-7 year-round (no DST), correctly.
    """
    tz = _venue_tz(venue_name)
    ref = ref_dt or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    offset = ref.astimezone(tz).utcoffset()
    if offset is None:
        return -4
    return int(offset.total_seconds() // 3600)


def _parse_game_hour(game_time: str, venue_name: str) -> float | None:
    """Extract local hour from game_time (ISO 8601 UTC string).

    Returns the local hour as a float (e.g. 19.5 for 7:30 PM) or None if
    game_time is unparseable. Uses ZoneInfo for the conversion so DST is
    handled correctly across the season boundaries (March / November).
    """
    if not game_time:
        return None

    # Normalize trailing 'Z' to +00:00 so fromisoformat parses it cleanly.
    clean = game_time.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(clean)
    except ValueError:
        return None

    # If the API returned a naive datetime, treat it as UTC.
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    local_dt = dt.astimezone(_venue_tz(venue_name))
    return local_dt.hour + local_dt.minute / 60.0


# ── public API ───────────────────────────────────────────────────────────────

def get_rest_factor(team_id: int, game_date: str, game_time: str = None) -> dict:
    """Detect fatigue signals from a team's recent schedule.

    Parameters
    ----------
    team_id : int
        The team_id to evaluate.
    game_date : str
        Reference date in YYYY-MM-DD format.
    game_time : str, optional
        Today's game time in ISO 8601 format (UTC). Used for day-after-night
        detection. If None, this check is skipped.

    Returns
    -------
    dict
        Keys:
        - day_after_night: bool — yesterday was a night game and today is a day game
        - timezone_change: int — 0/1/2/3 timezone-hour difference from yesterday's venue
        - consecutive_games: int — number of consecutive days with games (including today)
        - is_doubleheader: bool — team has 2+ games on game_date
        - long_road_trip: bool — 7+ consecutive away games
        - road_trip_length: int — current consecutive away games count
        - fatigue_adjustment: float — -0.3 to 0.0 composite penalty
    """
    print(f"[travel_rest] Analyzing rest factors for team {team_id} on {game_date}...")

    result = {
        "day_after_night": False,
        "timezone_change": 0,
        "consecutive_games": 1,
        "is_doubleheader": False,
        "long_road_trip": False,
        "road_trip_length": 0,
        "fatigue_adjustment": 0.0,
    }

    conn = _conn()

    try:
        ref_date = datetime.strptime(game_date, "%Y-%m-%d").date()
    except ValueError:
        print(f"[travel_rest] Invalid date format: {game_date}")
        conn.close()
        return result

    # ── Fetch recent games (last 14 days) for the team ───────────────────────
    lookback_date = (ref_date - timedelta(days=14)).isoformat()

    recent_games = conn.execute(
        """
        SELECT game_id, game_date, home_team_id, away_team_id,
               game_time, venue_name, status
        FROM games
        WHERE (home_team_id = ? OR away_team_id = ?)
          AND game_date >= ?
          AND game_date <= ?
        ORDER BY game_date ASC, game_time ASC
        """,
        (team_id, team_id, lookback_date, game_date),
    ).fetchall()

    if not recent_games:
        print(f"[travel_rest] No recent games found for team {team_id}")
        conn.close()
        return result

    # Organize games by date
    games_by_date = {}
    for g in recent_games:
        d = g["game_date"]
        if d not in games_by_date:
            games_by_date[d] = []
        games_by_date[d].append(g)

    # ── 1. Doubleheader check ────────────────────────────────────────────────
    today_games = games_by_date.get(game_date, [])
    if len(today_games) >= 2:
        result["is_doubleheader"] = True
        print(f"[travel_rest]   Doubleheader detected: {len(today_games)} games on {game_date}")

    # ── 2. Day game after night game ─────────────────────────────────────────
    yesterday = (ref_date - timedelta(days=1)).isoformat()
    yesterday_games = games_by_date.get(yesterday, [])

    if yesterday_games and game_time:
        # Get yesterday's last game
        last_yesterday = yesterday_games[-1]
        yesterday_venue = last_yesterday["venue_name"] or ""
        yesterday_time = last_yesterday["game_time"]

        yesterday_hour = _parse_game_hour(yesterday_time, yesterday_venue)
        today_venue = ""
        if today_games:
            today_venue = today_games[0]["venue_name"] or ""
        today_hour = _parse_game_hour(game_time, today_venue)

        if yesterday_hour is not None and today_hour is not None:
            # Night game = started after 6 PM local, day game = started before 3 PM local
            if yesterday_hour >= 18.0 and today_hour < 15.0:
                result["day_after_night"] = True
                print(f"[travel_rest]   Day game after night game detected "
                      f"(yesterday {yesterday_hour:.1f}h, today {today_hour:.1f}h local)")

    # ── 3. Timezone change from yesterday ────────────────────────────────────
    if yesterday_games and today_games:
        yesterday_venue = yesterday_games[-1]["venue_name"] or ""
        today_venue = today_games[0]["venue_name"] or ""

        # Compute offsets at game_date so DST transitions are handled (a team
        # crossing March 9 → March 10 in the same Eastern zone does not pick up
        # a phantom 1-hour "tz change").
        ref_dt = datetime.combine(ref_date, datetime.min.time(), tzinfo=timezone.utc)
        tz_yesterday = _venue_offset_hours(yesterday_venue, ref_dt)
        tz_today = _venue_offset_hours(today_venue, ref_dt)
        tz_diff = abs(tz_today - tz_yesterday)
        result["timezone_change"] = tz_diff

        if tz_diff > 0:
            print(f"[travel_rest]   Timezone change: {tz_diff}h "
                  f"({yesterday_venue} UTC{tz_yesterday:+d} -> {today_venue} UTC{tz_today:+d})")

    # ── 4. Consecutive games (no off day) ────────────────────────────────────
    consecutive = 0
    check_date = ref_date
    while True:
        d_str = check_date.isoformat()
        if d_str in games_by_date:
            consecutive += 1
            check_date -= timedelta(days=1)
        else:
            break

        # Safety limit
        if consecutive >= 20:
            break

    result["consecutive_games"] = consecutive
    if consecutive >= 4:
        print(f"[travel_rest]   Consecutive games: {consecutive} in a row (no off day)")

    # ── 5. Long road trip — consecutive away games ───────────────────────────
    away_streak = 0
    check_date = ref_date
    while True:
        d_str = check_date.isoformat()
        day_games = games_by_date.get(d_str, [])
        if not day_games:
            break

        # Check if team is the away team in all games this day
        all_away = all(g["away_team_id"] == team_id for g in day_games)
        if all_away:
            away_streak += 1
            check_date -= timedelta(days=1)
        else:
            break

        if away_streak >= 20:
            break

    result["road_trip_length"] = away_streak
    if away_streak >= 7:
        result["long_road_trip"] = True
        print(f"[travel_rest]   Long road trip: {away_streak} consecutive away games")

    # ── Compute fatigue_adjustment ───────────────────────────────────────────
    adjustment = 0.0

    # Day after night game: -0.10
    if result["day_after_night"]:
        adjustment -= 0.10

    # Timezone change 2+: -0.15
    if result["timezone_change"] >= 2:
        adjustment -= 0.15

    # 4+ consecutive games: -0.05
    if result["consecutive_games"] >= 4:
        adjustment -= 0.05

    # Cap at -0.30
    adjustment = max(-0.30, adjustment)
    result["fatigue_adjustment"] = round(adjustment, 2)

    conn.close()

    print(f"[travel_rest] Team {team_id} on {game_date}: "
          f"consec={result['consecutive_games']}, tz_change={result['timezone_change']}, "
          f"day_after_night={result['day_after_night']}, "
          f"doubleheader={result['is_doubleheader']}, "
          f"road_trip={result['road_trip_length']}, "
          f"fatigue_adj={result['fatigue_adjustment']:+.2f}")

    return result
