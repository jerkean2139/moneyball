"""MLB data client — wraps MLB-StatsAPI and persists to SQLite."""

import sys
import os
import sqlite3
from datetime import date, datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import DB_PATH, MLB_STATS_API  # noqa: F401

import statsapi


# ── helpers ──────────────────────────────────────────────────────────────────

def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _upsert_game(conn: sqlite3.Connection, game: dict) -> None:
    conn.execute(
        """
        INSERT INTO games
            (game_id, game_date, home_team_id, away_team_id,
             home_starter_id, away_starter_id, game_time,
             venue_name, status, home_score, away_score)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(game_id) DO UPDATE SET
            status          = excluded.status,
            home_score      = excluded.home_score,
            away_score      = excluded.away_score,
            home_starter_id = excluded.home_starter_id,
            away_starter_id = excluded.away_starter_id,
            game_time       = excluded.game_time,
            venue_name      = excluded.venue_name
        """,
        (
            game["game_id"],
            game["game_date"],
            game["home_team_id"],
            game["away_team_id"],
            game.get("home_starter_id"),
            game.get("away_starter_id"),
            game.get("game_time"),
            game.get("venue_name"),
            game.get("status", "scheduled"),
            game.get("home_score"),
            game.get("away_score"),
        ),
    )


# ── public API ────────────────────────────────────────────────────────────────

def _extract_pitcher_ids(raw_date_games: list) -> dict:
    """Return a dict mapping gamePk → (home_pitcher_id, away_pitcher_id) from raw API JSON."""
    mapping = {}
    for game in raw_date_games:
        pk = game.get("gamePk")
        home_pp = game.get("teams", {}).get("home", {}).get("probablePitcher", {})
        away_pp = game.get("teams", {}).get("away", {}).get("probablePitcher", {})
        mapping[pk] = (home_pp.get("id"), away_pp.get("id"))
    return mapping


def fetch_schedule(game_date: str) -> list:
    """Fetch MLB games for a date.

    Parameters
    ----------
    game_date : str
        Date string in YYYY-MM-DD format.

    Returns
    -------
    list[dict]
        Each dict has keys: game_id, home_team_id, away_team_id,
        home_starter_id, away_starter_id, game_time, venue_name,
        status, home_score, away_score.
    """
    print(f"[mlb_client] Fetching schedule for {game_date} …")

    # Use statsapi.schedule for the structured data
    try:
        raw = statsapi.schedule(date=game_date)
    except Exception as exc:
        print(f"[mlb_client] ERROR fetching schedule: {exc}")
        return []

    # Also fetch raw JSON to extract pitcher IDs (schedule() only returns names)
    pitcher_id_map: dict = {}
    try:
        raw_json = statsapi.get(
            "schedule",
            {
                "date": game_date,
                "sportId": "1",
                "hydrate": "probablePitcher",
            },
        )
        for date_entry in raw_json.get("dates", []):
            raw_games = date_entry.get("games", [])
            pitcher_id_map.update(_extract_pitcher_ids(raw_games))
    except Exception as exc:
        print(f"[mlb_client] WARNING: could not fetch pitcher IDs: {exc}")

    games = []
    conn = _conn()
    try:
        for g in raw:
            game_id = g.get("game_id")
            home_starter_id, away_starter_id = pitcher_id_map.get(game_id, (None, None))

            # Scores come as strings ("0") or ints; normalise
            home_score = g.get("home_score")
            away_score = g.get("away_score")
            try:
                home_score = int(home_score) if home_score not in (None, "") else None
            except (TypeError, ValueError):
                home_score = None
            try:
                away_score = int(away_score) if away_score not in (None, "") else None
            except (TypeError, ValueError):
                away_score = None

            game_dict = {
                "game_id":         game_id,
                "game_date":       game_date,
                "home_team_id":    g.get("home_id"),
                "away_team_id":    g.get("away_id"),
                "home_starter_id": home_starter_id,
                "away_starter_id": away_starter_id,
                "game_time":       g.get("game_datetime"),
                "venue_name":      g.get("venue_name"),
                "status":          g.get("status", "scheduled"),
                "home_score":      home_score,
                "away_score":      away_score,
            }
            _upsert_game(conn, game_dict)
            games.append(game_dict)

        conn.commit()
        print(f"[mlb_client] Stored {len(games)} games for {game_date}.")
    except Exception as exc:
        print(f"[mlb_client] ERROR storing games: {exc}")
        conn.rollback()
    finally:
        conn.close()

    return games


def fetch_pitcher_season_stats(player_id: int, season: int = 2026) -> dict:
    """Fetch season pitching stats for one pitcher.

    Returns
    -------
    dict or None
        Keys: era, whip, k_per_9, bb_per_9, innings_pitched,
              games_started, wins, losses.
        Returns None if no stats found.
    """
    print(f"[mlb_client] Fetching pitcher stats for player {player_id}, season {season} …")
    try:
        data = statsapi.player_stat_data(
            player_id,
            group="pitching",
            type="season",
            sportId=1,
        )
    except Exception as exc:
        print(f"[mlb_client] ERROR fetching pitcher stats: {exc}")
        return None

    # data is a dict with 'stats' list
    stats_list = data.get("stats", [])
    if not stats_list:
        print(f"[mlb_client] No pitching stats found for player {player_id}.")
        return None

    # Find the correct season entry
    season_stats = None
    for entry in stats_list:
        if str(entry.get("season", "")) == str(season):
            season_stats = entry.get("stats", {})
            break

    if season_stats is None:
        # Try the first entry if season matching fails
        season_stats = stats_list[0].get("stats", {})

    if not season_stats:
        print(f"[mlb_client] Empty stats dict for player {player_id}.")
        return None

    def _float(key: str, fallback=None):
        val = season_stats.get(key)
        if val in (None, "", "-.--", "-.---", "--"):
            return fallback
        try:
            return float(val)
        except (TypeError, ValueError):
            return fallback

    def _int(key: str, fallback=None):
        val = season_stats.get(key)
        if val in (None, ""):
            return fallback
        try:
            return int(val)
        except (TypeError, ValueError):
            return fallback

    result = {
        "era":             _float("era"),
        "whip":            _float("whip"),
        "k_per_9":         _float("strikeoutsPer9Inn"),
        "bb_per_9":        _float("walksPer9Inn"),
        "innings_pitched": _float("inningsPitched"),
        "games_started":   _int("gamesStarted"),
        "wins":            _int("wins"),
        "losses":          _int("losses"),
    }

    # Persist to pitcher_stats table
    today = date.today().isoformat()
    conn = _conn()
    try:
        conn.execute(
            """
            INSERT INTO pitcher_stats
                (player_id, stat_date, season, era, whip, k_per_9, bb_per_9,
                 innings_pitched, games_started, wins, losses)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(player_id, stat_date, season) DO UPDATE SET
                era             = excluded.era,
                whip            = excluded.whip,
                k_per_9         = excluded.k_per_9,
                bb_per_9        = excluded.bb_per_9,
                innings_pitched = excluded.innings_pitched,
                games_started   = excluded.games_started,
                wins            = excluded.wins,
                losses          = excluded.losses
            """,
            (
                player_id,
                today,
                season,
                result["era"],
                result["whip"],
                result["k_per_9"],
                result["bb_per_9"],
                result["innings_pitched"],
                result["games_started"],
                result["wins"],
                result["losses"],
            ),
        )
        conn.commit()
    except Exception as exc:
        print(f"[mlb_client] ERROR storing pitcher stats: {exc}")
        conn.rollback()
    finally:
        conn.close()

    print(f"[mlb_client] Pitcher {player_id}: ERA={result['era']}, WHIP={result['whip']}")
    return result


def fetch_team_batting_stats(team_id: int, season: int = 2026) -> dict:
    """Fetch team season batting stats.

    Uses statsapi.get('team_stats', ...) to retrieve JSON, then extracts
    ops and runs/runs_per_game from the hitting stat group.

    Returns
    -------
    dict
        Keys: ops, runs_per_game (and runs if available).
    """
    print(f"[mlb_client] Fetching team batting stats for team {team_id}, season {season} …")
    try:
        data = statsapi.get(
            "team_stats",
            {
                "teamId": team_id,
                "group": "hitting",
                "stats": "season",
                "season": season,
            },
        )
    except Exception as exc:
        print(f"[mlb_client] ERROR fetching team batting stats: {exc}")
        return {}

    result: dict = {}

    # data structure: {"stats": [{"splits": [{"stat": {...}}]}]}
    stats_list = data.get("stats", [])
    stat_dict: dict = {}
    for group in stats_list:
        splits = group.get("splits", [])
        if splits:
            stat_dict = splits[0].get("stat", {})
            break

    if not stat_dict:
        print(f"[mlb_client] No hitting stat splits for team {team_id}.")
        return {}

    def _float(key: str, fallback=None):
        val = stat_dict.get(key)
        if val in (None, "", "-.--", "-.---", "--"):
            return fallback
        try:
            return float(val)
        except (TypeError, ValueError):
            return fallback

    def _int(key: str, fallback=None):
        val = stat_dict.get(key)
        if val in (None, ""):
            return fallback
        try:
            return int(val)
        except (TypeError, ValueError):
            return fallback

    ops = _float("ops")
    runs = _int("runs")
    games = _int("gamesPlayed")

    if ops is not None:
        result["ops"] = ops
    if runs is not None:
        result["runs"] = runs
    if games and games > 0 and runs is not None:
        result["runs_per_game"] = round(runs / games, 3)

    if not result:
        print(f"[mlb_client] Could not extract team batting stats for team {team_id}.")
        return {}

    # Persist
    today = date.today().isoformat()
    conn = _conn()
    try:
        conn.execute(
            """
            INSERT INTO team_batting
                (team_id, stat_date, season, ops, runs_per_game)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(team_id, stat_date, season) DO UPDATE SET
                ops           = excluded.ops,
                runs_per_game = excluded.runs_per_game
            """,
            (
                team_id,
                today,
                season,
                result.get("ops"),
                result.get("runs_per_game"),
            ),
        )
        conn.commit()
    except Exception as exc:
        print(f"[mlb_client] ERROR storing team batting stats: {exc}")
        conn.rollback()
    finally:
        conn.close()

    print(f"[mlb_client] Team {team_id}: OPS={result.get('ops')}, R/G={result.get('runs_per_game')}")
    return result


def fetch_game_results(game_date: str) -> list:
    """Fetch final scores for completed games on a date.

    Returns
    -------
    list[dict]
        Each dict: game_id, home_score, away_score, status.
    """
    print(f"[mlb_client] Fetching game results for {game_date} …")
    try:
        raw = statsapi.schedule(date=game_date)
    except Exception as exc:
        print(f"[mlb_client] ERROR fetching game results: {exc}")
        return []

    results = []
    conn = _conn()
    try:
        for g in raw:
            status = g.get("status", "")
            if status.lower() not in ("final", "game over"):
                continue
            record = {
                "game_id":    g.get("game_id"),
                "home_score": g.get("home_score"),
                "away_score": g.get("away_score"),
                "status":     status,
            }
            results.append(record)
            # Update the games table with final scores
            conn.execute(
                """
                UPDATE games
                SET status = ?, home_score = ?, away_score = ?
                WHERE game_id = ?
                """,
                (status, record["home_score"], record["away_score"], record["game_id"]),
            )
        conn.commit()
        print(f"[mlb_client] Found {len(results)} final games for {game_date}.")
    except Exception as exc:
        print(f"[mlb_client] ERROR updating game results: {exc}")
        conn.rollback()
    finally:
        conn.close()

    return results


def fetch_pitcher_boxscore_stats(game_id: int) -> dict:
    """Fetch per-pitcher strikeout totals from the game boxscore.

    Hits: GET /api/v1/game/{gamePk}/boxscore

    Returns
    -------
    dict
        Maps lowercase full name → strikeouts (int), e.g.
        {"gerrit cole": 9, "clay holmes": 1}
        Returns {} on any failure.
    """
    import requests as _req
    url = f"https://statsapi.mlb.com/api/v1/game/{game_id}/boxscore"
    try:
        resp = _req.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        print(f"[mlb_client] boxscore fetch failed for game {game_id}: {exc}")
        return {}

    result: dict = {}
    for side in ("home", "away"):
        team = data.get("teams", {}).get(side, {})
        players = team.get("players", {})
        pitcher_ids = set(team.get("pitchers", []))
        for pid in pitcher_ids:
            pdata = players.get(f"ID{pid}", {})
            name = pdata.get("person", {}).get("fullName", "")
            ks = pdata.get("stats", {}).get("pitching", {}).get("strikeOuts", None)
            if name and ks is not None:
                result[name.lower()] = int(ks)

    print(f"[mlb_client] Boxscore Ks for game {game_id}: {result}")
    return result


def fetch_f5_scores(game_id: int) -> dict | None:
    """Fetch first-5-innings runs for both teams from the linescore.

    Returns {"home_f5": int, "away_f5": int, "complete": bool} or None on failure.
    `complete` is False when the game ended before the bottom of the 5th
    (rain-shortened, walkoff in the 5th with home team batting, etc.) — F5
    bets in those cases should be voided / pushed, not graded.
    """
    import requests as _req
    url = f"https://statsapi.mlb.com/api/v1/game/{game_id}/linescore"
    try:
        resp = _req.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        print(f"[mlb_client] linescore fetch failed for game {game_id}: {exc}")
        return None

    innings = data.get("innings", [])
    home_f5 = 0
    away_f5 = 0
    home_innings_played = 0
    away_innings_played = 0

    for inn in innings:
        num = inn.get("num", 0)
        if num < 1 or num > 5:
            continue
        home = inn.get("home", {})
        away = inn.get("away", {})
        if "runs" in away:
            away_f5 += int(away["runs"] or 0)
            away_innings_played += 1
        if "runs" in home:
            home_f5 += int(home["runs"] or 0)
            home_innings_played += 1

    # Top of the 5th means away has batted 5 times; bottom of 5th means home has too.
    # We require both teams to have completed 5 innings for an F5 bet to grade
    # cleanly. If the home team is leading after the top of the 5th, they may
    # not bat in the bottom of the 5th in a walkoff or shortened scenario.
    complete = (away_innings_played >= 5 and home_innings_played >= 5)

    print(f"[mlb_client] F5 game {game_id}: away={away_f5} home={home_f5} "
          f"(complete={complete}, innings: away={away_innings_played} home={home_innings_played})")
    return {"home_f5": home_f5, "away_f5": away_f5, "complete": complete}


def seed_teams() -> None:
    """Seed the teams table with all 30 MLB teams."""
    print("[mlb_client] Seeding teams table …")
    try:
        data = statsapi.get("teams", {"sportId": 1})
    except Exception as exc:
        print(f"[mlb_client] ERROR fetching teams: {exc}")
        return

    teams = data.get("teams", [])
    if not teams:
        print("[mlb_client] No team data returned.")
        return

    conn = _conn()
    inserted = 0
    try:
        for t in teams:
            team_id = t.get("id")
            abbreviation = t.get("abbreviation", "")
            name = t.get("name", "")
            league = t.get("league", {}).get("name", "")
            division = t.get("division", {}).get("name", "")
            park_name = t.get("venue", {}).get("name", "")

            conn.execute(
                """
                INSERT INTO teams (team_id, abbreviation, name, league, division, park_name)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(team_id) DO UPDATE SET
                    abbreviation = excluded.abbreviation,
                    name         = excluded.name,
                    league       = excluded.league,
                    division     = excluded.division,
                    park_name    = excluded.park_name
                """,
                (team_id, abbreviation, name, league, division, park_name),
            )
            inserted += 1

        conn.commit()
        print(f"[mlb_client] Seeded {inserted} teams.")
    except Exception as exc:
        print(f"[mlb_client] ERROR seeding teams: {exc}")
        conn.rollback()
    finally:
        conn.close()
