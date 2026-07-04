"""Bullpen data client — fetches team bullpen (reliever) stats from MLB-StatsAPI."""

import sys
import os
import sqlite3
from datetime import date, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import DB_PATH

import statsapi


# ── helpers ──────────────────────────────────────────────────────────────────

def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _float(val, fallback=None):
    """Safely convert a value to float."""
    if val in (None, "", "-.--", "-.---", "--", "INF", "Infinity", "-Infinity"):
        return fallback
    try:
        return float(val)
    except (TypeError, ValueError):
        return fallback


def _int(val, fallback=None):
    """Safely convert a value to int."""
    if val in (None, ""):
        return fallback
    try:
        return int(val)
    except (TypeError, ValueError):
        return fallback


# ── roster / reliever identification ─────────────────────────────────────────

def _fetch_team_roster(team_id: int, season: int) -> list[dict]:
    """Fetch the 40-man roster for a team and return pitcher entries.

    Returns
    -------
    list[dict]
        Each dict has keys: player_id, full_name, position_abbreviation,
        position_type.
    """
    print(f"[bullpen_client] Fetching roster for team {team_id}, season {season}...")
    try:
        data = statsapi.get(
            "team_roster",
            {"teamId": team_id, "rosterType": "active", "season": season},
        )
    except Exception as exc:
        print(f"[bullpen_client] ERROR fetching roster: {exc}")
        return []

    roster = data.get("roster", [])
    pitchers: list[dict] = []
    for entry in roster:
        person = entry.get("person", {})
        position = entry.get("position", {})
        pos_type = position.get("type", "")
        pos_abbrev = position.get("abbreviation", "")

        if pos_type == "Pitcher" or pos_abbrev in ("P", "RP", "CL", "SP"):
            pitchers.append({
                "player_id": person.get("id"),
                "full_name": person.get("fullName", ""),
                "position_abbreviation": pos_abbrev,
                "position_type": pos_type,
            })

    return pitchers


def _classify_relievers(pitchers: list[dict]) -> tuple[list[int], list[int]]:
    """Split pitcher roster entries into starter IDs and reliever IDs.

    Heuristic: pitchers with position abbreviation 'SP' are starters.
    Everyone else on the pitching staff (RP, CL, P) is a reliever.

    Returns
    -------
    tuple[list[int], list[int]]
        (starter_ids, reliever_ids)
    """
    starters: list[int] = []
    relievers: list[int] = []

    for p in pitchers:
        pid = p.get("player_id")
        if pid is None:
            continue
        abbrev = p.get("position_abbreviation", "")
        if abbrev == "SP":
            starters.append(pid)
        else:
            relievers.append(pid)

    return starters, relievers


# ── individual pitcher stats ─────────────────────────────────────────────────

def _fetch_pitcher_stats(player_id: int, season: int) -> dict | None:
    """Fetch season pitching stats for one player.

    Returns a raw stat dict or None.
    """
    try:
        data = statsapi.player_stat_data(
            player_id, group="pitching", type="season", sportId=1,
        )
    except Exception:
        return None

    stats_list = data.get("stats", [])
    for entry in stats_list:
        if str(entry.get("season", "")) == str(season):
            return entry.get("stats", {})

    # Fall back to first available entry
    if stats_list:
        return stats_list[0].get("stats", {})

    return None


# ── aggregate reliever stats ─────────────────────────────────────────────────

def _aggregate_reliever_stats(reliever_ids: list[int], season: int) -> dict:
    """Fetch and aggregate season stats across all relievers.

    Returns
    -------
    dict
        Aggregated: era, whip, k_per_9, save_pct, innings_pitched, fip.
    """
    total_ip = 0.0
    total_er = 0.0
    total_hits = 0
    total_bb = 0
    total_k = 0
    total_saves = 0
    total_save_opps = 0
    total_hr = 0
    pitcher_count = 0

    for pid in reliever_ids:
        stats = _fetch_pitcher_stats(pid, season)
        if not stats:
            continue

        ip = _float(stats.get("inningsPitched"), 0.0)
        if ip <= 0:
            continue

        pitcher_count += 1
        total_ip += ip
        total_er += _float(stats.get("earnedRuns"), 0.0)
        total_hits += _int(stats.get("hits"), 0)
        total_bb += _int(stats.get("baseOnBalls"), 0)
        total_k += _int(stats.get("strikeOuts"), 0)
        total_saves += _int(stats.get("saves"), 0)
        total_save_opps += _int(stats.get("saveOpportunities"), 0)
        total_hr += _int(stats.get("homeRuns"), 0)

    if total_ip <= 0:
        return {}

    era = round((total_er / total_ip) * 9.0, 3)
    whip = round((total_hits + total_bb) / total_ip, 3)
    k_per_9 = round((total_k / total_ip) * 9.0, 2)
    save_pct = round(total_saves / total_save_opps * 100, 1) if total_save_opps > 0 else None

    # Simplified FIP: ((13*HR + 3*BB - 2*K) / IP) + 3.10
    fip_constant = 3.10
    fip = round(((13 * total_hr + 3 * total_bb - 2 * total_k) / total_ip) + fip_constant, 3)

    return {
        "era": era,
        "whip": whip,
        "k_per_9": k_per_9,
        "fip": fip,
        "save_pct": save_pct,
        "innings_pitched": round(total_ip, 1),
        "pitcher_count": pitcher_count,
    }


# ── team-level pitching stats (fallback) ────────────────────────────────────

def _fetch_team_pitching_stats(team_id: int, season: int) -> dict:
    """Fetch team-level season pitching stats as a fallback.

    This returns combined staff numbers.  Used when the roster-based
    approach fails or yields too few innings.
    """
    print(f"[bullpen_client] Fetching team pitching stats for team {team_id}, season {season}...")
    try:
        data = statsapi.get(
            "team_stats",
            {
                "teamId": team_id,
                "group": "pitching",
                "stats": "season",
                "season": season,
            },
        )
    except Exception as exc:
        print(f"[bullpen_client] ERROR fetching team pitching stats: {exc}")
        return {}

    stats_list = data.get("stats", [])
    for group in stats_list:
        splits = group.get("splits", [])
        if splits:
            return splits[0].get("stat", {})

    return {}


def _estimate_bullpen_from_team(team_stats: dict) -> dict:
    """Estimate bullpen stats from team-level pitching stats.

    Heuristic: starters throw ~60% of team IP, relievers ~40%.

    In modern MLB (2022-2025), reliever ERA is generally **at or below** team
    ERA, not above. League aggregates 2024: starters ~4.10 ERA, relievers
    ~3.95 ERA. The previous +0.35 estimate had the sign backward and
    systematically inflated bullpen weakness.

    This is still a rough fallback — when it fires, log a loud warning so
    callers know they're working with team-derived numbers and not actual
    reliever aggregation. Always prefer the roster-based path.
    """
    team_ip = _float(team_stats.get("inningsPitched"), 0.0)
    team_era = _float(team_stats.get("era"))
    team_whip = _float(team_stats.get("whip"))
    team_k9 = _float(team_stats.get("strikeoutsPer9Inn"))
    saves = _int(team_stats.get("saves"), 0)
    save_opps = _int(team_stats.get("saveOpportunities"), 0)

    if team_ip <= 0 or team_era is None:
        return {}

    print("[bullpen_client] WARNING: using team-pitching estimate as bullpen fallback. "
          "Roster-based aggregation is preferred — investigate why it failed.")

    # Modern adjustment: reliever ERA ≈ team ERA - 0.15 (relievers slightly
    # better than overall team in recent seasons). WHIP and K/9 also better
    # for relievers as they pitch in shorter bursts.
    bp_era = round(team_era - 0.15, 3) if team_era is not None else None
    bp_whip = round(team_whip - 0.02, 3) if team_whip is not None else None
    bp_k9 = round(team_k9 + 0.8, 2) if team_k9 is not None else None
    bp_ip = round(team_ip * 0.40, 1)
    save_pct = round(saves / save_opps * 100, 1) if save_opps > 0 else None

    return {
        "era": bp_era,
        "whip": bp_whip,
        "k_per_9": bp_k9,
        "fip": None,
        "save_pct": save_pct,
        "innings_pitched": bp_ip,
        "pitcher_count": 0,
        "estimate_source": "team_fallback",
    }


# ── recent usage (last 7 days) ──────────────────────────────────────────────

def _fetch_recent_usage(team_id: int, season: int) -> dict:
    """Estimate bullpen usage over the last 7 days.

    Fetches the team's recent schedule and looks at game logs to estimate
    reliever innings.  Returns a dict with last_7_innings and last_7_era.
    """
    today = date.today()
    start = today - timedelta(days=7)
    start_str = start.strftime("%m/%d/%Y")
    end_str = today.strftime("%m/%d/%Y")

    print(f"[bullpen_client] Fetching recent usage for team {team_id} ({start.isoformat()} to {today.isoformat()})...")

    try:
        schedule_data = statsapi.get(
            "schedule",
            {
                "teamId": team_id,
                "startDate": start_str,
                "endDate": end_str,
                "sportId": 1,
                "hydrate": "linescore",
            },
        )
    except Exception as exc:
        print(f"[bullpen_client] WARNING: could not fetch recent schedule: {exc}")
        return {"last_7_innings": None, "last_7_era": None}

    # Count games in last 7 days and estimate bullpen IP per game (~3 IP avg)
    game_count = 0
    dates = schedule_data.get("dates", [])
    for d in dates:
        for g in d.get("games", []):
            status = g.get("status", {}).get("detailedState", "")
            if status.lower() in ("final", "game over", "completed early"):
                game_count += 1

    # Average MLB bullpen throws ~3.0 IP per game
    estimated_bp_ip = round(game_count * 3.0, 1)

    # Try to get a more precise estimate from game-level boxscores
    total_bp_ip = 0.0
    total_bp_er = 0.0
    precise = False

    for d in dates:
        for g in d.get("games", []):
            status = g.get("status", {}).get("detailedState", "")
            if status.lower() not in ("final", "game over", "completed early"):
                continue
            game_pk = g.get("gamePk")
            if game_pk is None:
                continue

            try:
                game_data = statsapi.get("game", {"gamePk": game_pk})
            except Exception:
                continue

            live = game_data.get("liveData", {})
            boxscore = live.get("boxscore", {})
            teams_box = boxscore.get("teams", {})

            # Determine if this team is home or away
            gd = game_data.get("gameData", {})
            gd_teams = gd.get("teams", {})
            if gd_teams.get("home", {}).get("id") == team_id:
                team_box = teams_box.get("home", {})
            elif gd_teams.get("away", {}).get("id") == team_id:
                team_box = teams_box.get("away", {})
            else:
                continue

            # Sum innings for relievers. The "starter" is whoever pitched the
            # most innings — NOT necessarily the first pitcher in pitching_order.
            # In opener games (Tampa Bay invented this, now common), pitcher #1
            # throws ~1 inning and the "bulk" pitcher #2 throws 4-5 — so the old
            # "skip i==0" logic mislabeled the bulk guy as a reliever.
            players = team_box.get("players", {})
            pitching_order = team_box.get("pitchers", [])

            # First pass: collect IP per pitcher and find the bulk arm
            pitcher_ips = []
            for pid in pitching_order:
                p = players.get(f"ID{pid}", {})
                p_stats = p.get("stats", {}).get("pitching", {})
                ip = _float(p_stats.get("inningsPitched", "0"), 0.0)
                er = _int(p_stats.get("earnedRuns"), 0)
                pitcher_ips.append((pid, ip, er))

            if not pitcher_ips:
                continue

            # Bulk pitcher = whoever threw the most innings, IF they threw 4+.
            # Otherwise treat all as relievers (rare, e.g. bullpen day).
            bulk_pid = None
            max_ip = max(ip for _, ip, _ in pitcher_ips)
            if max_ip >= 4.0:
                for pid, ip, _ in pitcher_ips:
                    if ip == max_ip:
                        bulk_pid = pid
                        break

            for pid, ip, er in pitcher_ips:
                if pid == bulk_pid:
                    continue
                total_bp_ip += ip
                total_bp_er += er
                precise = True

    if precise and total_bp_ip > 0:
        last_7_ip = round(total_bp_ip, 1)
        last_7_era = round((total_bp_er / total_bp_ip) * 9.0, 3)
    else:
        last_7_ip = estimated_bp_ip if estimated_bp_ip > 0 else None
        last_7_era = None

    print(f"[bullpen_client] Last 7 days: {game_count} games, ~{last_7_ip} bullpen IP")
    return {"last_7_innings": last_7_ip, "last_7_era": last_7_era}


# ── persistence ──────────────────────────────────────────────────────────────

def _store_bullpen_stats(team_id: int, season: int, stats: dict) -> None:
    """Upsert a row in the team_bullpen table."""
    today = date.today().isoformat()
    conn = _conn()
    try:
        conn.execute(
            """
            INSERT INTO team_bullpen
                (team_id, stat_date, season, era, whip, k_per_9, fip,
                 save_pct, innings_pitched, last_7_era, last_7_innings)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(team_id, stat_date, season) DO UPDATE SET
                era             = excluded.era,
                whip            = excluded.whip,
                k_per_9         = excluded.k_per_9,
                fip             = excluded.fip,
                save_pct        = excluded.save_pct,
                innings_pitched = excluded.innings_pitched,
                last_7_era      = excluded.last_7_era,
                last_7_innings  = excluded.last_7_innings
            """,
            (
                team_id,
                today,
                season,
                stats.get("era"),
                stats.get("whip"),
                stats.get("k_per_9"),
                stats.get("fip"),
                stats.get("save_pct"),
                stats.get("innings_pitched"),
                stats.get("last_7_era"),
                stats.get("last_7_innings"),
            ),
        )
        conn.commit()
    except Exception as exc:
        print(f"[bullpen_client] ERROR storing bullpen stats: {exc}")
        conn.rollback()
    finally:
        conn.close()


# ── public API ───────────────────────────────────────────────────────────────

def fetch_bullpen_stats(team_id: int, season: int = 2026) -> dict:
    """Fetch bullpen (reliever) stats for a team.

    Strategy:
    1. Fetch the active roster and identify relievers vs starters.
    2. Aggregate season stats across all relievers for ERA, WHIP, K/9,
       FIP, save%, and total IP.
    3. If the roster-based approach fails or yields too few innings,
       fall back to team-level pitching stats with a heuristic split.
    4. Fetch recent schedule to estimate last-7-day bullpen usage.
    5. Persist to the ``team_bullpen`` table.

    Parameters
    ----------
    team_id : int
        MLB team identifier.
    season : int
        Season year (default 2026).

    Returns
    -------
    dict
        Keys: era, whip, k_per_9, fip, save_pct, innings_pitched,
        last_7_era, last_7_innings, pitcher_count, source.
        Returns empty dict on total failure.
    """
    print(f"[bullpen_client] Fetching bullpen stats for team {team_id}, season {season}...")

    result: dict = {}
    source = "none"

    # ── Approach 1: roster-based reliever aggregation ────────────────────
    # Minimum thresholds before we trust the aggregate. Below these, the
    # fallback to team-level pitching is more reliable than an aggregate
    # of two relievers with 8 IP between them.
    MIN_RELIEVERS = 5
    MIN_RELIEVER_IP = 30.0

    pitchers = _fetch_team_roster(team_id, season)
    if pitchers:
        starters, relievers = _classify_relievers(pitchers)
        print(f"[bullpen_client] Roster: {len(starters)} starters, {len(relievers)} relievers")

        if len(relievers) >= MIN_RELIEVERS:
            print(f"[bullpen_client] Aggregating stats for {len(relievers)} relievers...")
            agg = _aggregate_reliever_stats(relievers, season)
            if agg and agg.get("innings_pitched", 0) >= MIN_RELIEVER_IP:
                result = agg
                source = "roster"
                print(
                    f"[bullpen_client] Reliever aggregate: ERA={agg.get('era')}, "
                    f"WHIP={agg.get('whip')}, K/9={agg.get('k_per_9')}, "
                    f"IP={agg.get('innings_pitched')}"
                )
            else:
                ip_have = agg.get("innings_pitched", 0) if agg else 0
                print(f"[bullpen_client] Roster aggregate too small "
                      f"({ip_have:.1f} IP < {MIN_RELIEVER_IP}) — falling back to team-level")
        else:
            print(f"[bullpen_client] Only {len(relievers)} relievers identified "
                  f"(< {MIN_RELIEVERS}) — falling back to team-level")

    # ── Approach 2: team-level fallback ──────────────────────────────────
    if not result:
        print("[bullpen_client] Falling back to team-level pitching stats...")
        team_stats = _fetch_team_pitching_stats(team_id, season)
        if team_stats:
            result = _estimate_bullpen_from_team(team_stats)
            source = "team_estimate"
            if result:
                print(
                    f"[bullpen_client] Team estimate: ERA≈{result.get('era')}, "
                    f"WHIP≈{result.get('whip')}, IP≈{result.get('innings_pitched')}"
                )

    if not result:
        print(f"[bullpen_client] Could not fetch bullpen stats for team {team_id}.")
        return {}

    # ── Recent usage ─────────────────────────────────────────────────────
    recent = _fetch_recent_usage(team_id, season)
    result["last_7_innings"] = recent.get("last_7_innings")
    result["last_7_era"] = recent.get("last_7_era")
    result["source"] = source

    # ── Persist ──────────────────────────────────────────────────────────
    _store_bullpen_stats(team_id, season, result)
    print(
        f"[bullpen_client] Stored bullpen stats for team {team_id}: "
        f"ERA={result.get('era')}, WHIP={result.get('whip')}, "
        f"K/9={result.get('k_per_9')}, save%={result.get('save_pct')}, "
        f"last7IP={result.get('last_7_innings')}"
    )

    return result


# ── CLI convenience ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json

    if len(sys.argv) < 2:
        print("Usage: python bullpen_client.py <team_id> [season]")
        sys.exit(1)

    tid = int(sys.argv[1])
    szn = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
    result = fetch_bullpen_stats(tid, szn)
    print(json.dumps(result, indent=2, default=str))
