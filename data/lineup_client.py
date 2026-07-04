"""Lineup data client — fetches confirmed batting orders from MLB-StatsAPI."""

import sys
import os
import sqlite3
from datetime import date

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import DB_PATH

import statsapi


# ── helpers ──────────────────────────────────────────────────────────────────

def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_lineups_table() -> None:
    """Create the lineups table if it does not exist."""
    conn = _conn()
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS lineups (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                game_id INTEGER NOT NULL,
                team_id INTEGER NOT NULL,
                batting_order INTEGER NOT NULL CHECK(batting_order BETWEEN 1 AND 9),
                player_id INTEGER NOT NULL,
                player_name TEXT NOT NULL,
                bats TEXT,
                position TEXT,
                UNIQUE(game_id, team_id, batting_order)
            );
            CREATE INDEX IF NOT EXISTS idx_lineups_game ON lineups(game_id);
        """)
        conn.commit()
    except Exception as exc:
        print(f"[lineup_client] ERROR creating lineups table: {exc}")
        conn.rollback()
    finally:
        conn.close()


# Run migration on import so the table is always available.
_ensure_lineups_table()


# ── internal extraction ──────────────────────────────────────────────────────

def _extract_batting_order(team_data: dict) -> list[dict]:
    """Extract the batting order from a team's boxscore data.

    Parameters
    ----------
    team_data : dict
        The home or away team dict from the boxscore response, containing
        'players', 'battingOrder', etc.

    Returns
    -------
    list[dict]
        Up to 9 entries, each with keys: batting_order, player_id,
        player_name, bats, position.  Empty list if lineup not posted.
    """
    batting_order_ids = team_data.get("battingOrder", [])
    if not batting_order_ids:
        return []

    players_dict = team_data.get("players", {})
    lineup: list[dict] = []

    for idx, pid in enumerate(batting_order_ids[:9], start=1):
        player_key = f"ID{pid}"
        player_info = players_dict.get(player_key, {})
        person = player_info.get("person", {})
        position = player_info.get("position", {})
        stats = player_info.get("stats", {})
        # Try to get batSide from person info
        bat_side = person.get("batSide", {})
        bats_code = bat_side.get("code") if isinstance(bat_side, dict) else None

        # Determine position abbreviation
        pos_abbrev = position.get("abbreviation", "") if isinstance(position, dict) else ""

        lineup.append({
            "batting_order": idx,
            "player_id": pid,
            "player_name": person.get("fullName", f"Player {pid}"),
            "bats": bats_code,
            "position": pos_abbrev,
        })

    return lineup


def _store_lineup(conn: sqlite3.Connection, game_id: int, team_id: int,
                  lineup: list[dict]) -> None:
    """Upsert a team's batting order into the lineups table."""
    for entry in lineup:
        conn.execute(
            """
            INSERT INTO lineups
                (game_id, team_id, batting_order, player_id, player_name, bats, position)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(game_id, team_id, batting_order) DO UPDATE SET
                player_id   = excluded.player_id,
                player_name = excluded.player_name,
                bats        = excluded.bats,
                position    = excluded.position
            """,
            (
                game_id,
                team_id,
                entry["batting_order"],
                entry["player_id"],
                entry["player_name"],
                entry.get("bats"),
                entry.get("position"),
            ),
        )


# ── public API ───────────────────────────────────────────────────────────────

def fetch_lineups(game_id: int) -> dict:
    """Fetch confirmed batting lineups for a game.

    Uses ``statsapi.get('game', {'gamePk': game_id})`` to pull the live
    boxscore / lineup data.  If the game has not started and lineups have
    not been posted yet, the ``*_confirmed`` flags will be ``False`` and
    the corresponding lineup lists will be empty.

    Parameters
    ----------
    game_id : int
        The MLB gamePk identifier.

    Returns
    -------
    dict
        Keys:
            home_lineup      – list[dict] with keys batting_order, player_id,
                               player_name, bats, position (up to 9 entries)
            away_lineup      – same structure for the away team
            home_confirmed   – bool, True if 9 batters are present
            away_confirmed   – bool, True if 9 batters are present
            home_team_id     – int or None
            away_team_id     – int or None
    """
    print(f"[lineup_client] Fetching lineups for game {game_id}...")

    empty_result = {
        "home_lineup": [],
        "away_lineup": [],
        "home_confirmed": False,
        "away_confirmed": False,
        "home_team_id": None,
        "away_team_id": None,
    }

    # ── Fetch game data from MLB StatsAPI ────────────────────────────────
    try:
        data = statsapi.get("game", {"gamePk": game_id})
    except Exception as exc:
        print(f"[lineup_client] ERROR fetching game data: {exc}")
        return empty_result

    if not data:
        print(f"[lineup_client] No data returned for game {game_id}.")
        return empty_result

    # ── Navigate to liveData → boxscore → teams ─────────────────────────
    live_data = data.get("liveData", {})
    boxscore = live_data.get("boxscore", {})
    teams = boxscore.get("teams", {})

    home_data = teams.get("home", {})
    away_data = teams.get("away", {})

    # Extract team IDs from gameData
    game_data = data.get("gameData", {})
    gd_teams = game_data.get("teams", {})
    home_team_id = gd_teams.get("home", {}).get("id")
    away_team_id = gd_teams.get("away", {}).get("id")

    # ── Extract batting orders ───────────────────────────────────────────
    home_lineup = _extract_batting_order(home_data)
    away_lineup = _extract_batting_order(away_data)

    home_confirmed = len(home_lineup) == 9
    away_confirmed = len(away_lineup) == 9

    # ── Try to fill in bats (handedness) from gameData.players ───────────
    gd_players = game_data.get("players", {})
    for lineup in (home_lineup, away_lineup):
        for entry in lineup:
            if entry.get("bats") is None:
                player_key = f"ID{entry['player_id']}"
                p_info = gd_players.get(player_key, {})
                bat_side = p_info.get("batSide", {})
                if isinstance(bat_side, dict):
                    entry["bats"] = bat_side.get("code")

    # ── Persist to DB ────────────────────────────────────────────────────
    conn = _conn()
    try:
        if home_lineup and home_team_id:
            _store_lineup(conn, game_id, home_team_id, home_lineup)
        if away_lineup and away_team_id:
            _store_lineup(conn, game_id, away_team_id, away_lineup)
        conn.commit()
        stored_count = len(home_lineup) + len(away_lineup)
        if stored_count:
            print(f"[lineup_client] Stored {stored_count} lineup entries for game {game_id}.")
    except Exception as exc:
        print(f"[lineup_client] ERROR storing lineups: {exc}")
        conn.rollback()
    finally:
        conn.close()

    # ── Log summary ──────────────────────────────────────────────────────
    if home_confirmed:
        names = [e["player_name"] for e in home_lineup]
        print(f"[lineup_client] Home lineup confirmed: {', '.join(names[:3])}...")
    else:
        print(f"[lineup_client] Home lineup NOT confirmed ({len(home_lineup)} batters found).")

    if away_confirmed:
        names = [e["player_name"] for e in away_lineup]
        print(f"[lineup_client] Away lineup confirmed: {', '.join(names[:3])}...")
    else:
        print(f"[lineup_client] Away lineup NOT confirmed ({len(away_lineup)} batters found).")

    return {
        "home_lineup": home_lineup,
        "away_lineup": away_lineup,
        "home_confirmed": home_confirmed,
        "away_confirmed": away_confirmed,
        "home_team_id": home_team_id,
        "away_team_id": away_team_id,
    }


# ── CLI convenience ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json

    if len(sys.argv) < 2:
        print("Usage: python lineup_client.py <game_id>")
        sys.exit(1)

    gid = int(sys.argv[1])
    result = fetch_lineups(gid)
    print(json.dumps(result, indent=2, default=str))
