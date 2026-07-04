"""Catcher framing data client — fetches catcher framing metrics from Baseball Savant."""

import sys
import os
import csv
import io
import sqlite3
from datetime import date

import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import DB_PATH


# ── Constants ────────────────────────────────────────────────────────────────

SAVANT_FRAMING_URL = (
    "https://baseballsavant.mlb.com/leaderboard/catcher-framing"
    "?type=catcher&year={season}&min=q&csv=true"
)


# ── helpers ──────────────────────────────────────────────────────────────────

def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _safe_float(row: dict, key: str):
    """Safely extract a float from a CSV dict row.  Returns None on missing/empty."""
    val = row.get(key)
    if val is None or val == "" or val == "null":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _safe_int(row: dict, key: str):
    """Safely extract an int from a CSV dict row.  Returns None on missing/empty."""
    val = row.get(key)
    if val is None or val == "" or val == "null":
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def _normalise_name(raw_name: str) -> str:
    """Normalise 'Last, First' to 'First Last' format."""
    name = raw_name.strip()
    if "," in name:
        parts = [p.strip() for p in name.split(",", 1)]
        if len(parts) == 2:
            return f"{parts[1]} {parts[0]}"
    return name


# ── table creation ───────────────────────────────────────────────────────────

def _ensure_table() -> None:
    """Create the catcher_framing table if it does not exist."""
    conn = _conn()
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS catcher_framing (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                player_id INTEGER,
                player_name TEXT NOT NULL,
                team TEXT,
                framing_runs REAL,
                framing_runs_per_game REAL,
                total_pitches_framed INTEGER,
                stat_date TEXT NOT NULL,
                season INTEGER NOT NULL,
                UNIQUE(player_name, stat_date, season)
            );
            CREATE INDEX IF NOT EXISTS idx_catcher_framing_team
                ON catcher_framing(team, season);
            CREATE INDEX IF NOT EXISTS idx_catcher_framing_player
                ON catcher_framing(player_name, season);
        """)
        conn.commit()
    except Exception as exc:
        print(f"[catcher_client] ERROR creating table: {exc}")
        conn.rollback()
    finally:
        conn.close()


# Run on import so the table is always available.
_ensure_table()


# ── CSV fetching ─────────────────────────────────────────────────────────────

def _fetch_framing_csv(season: int) -> list[dict]:
    """Download catcher framing CSV from Baseball Savant and return rows as dicts."""
    url = SAVANT_FRAMING_URL.format(season=season)
    print(f"[catcher_client] Fetching catcher framing CSV for {season}...")
    headers = {
        "User-Agent": "MoneyballAI/1.0 (research; baseball stats)",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        print(f"[catcher_client] ERROR fetching framing data: {exc}")
        return []

    text = resp.text.strip()
    if not text:
        print("[catcher_client] WARNING: empty response for catcher framing")
        return []

    # Strip BOM if present
    if text.startswith("\ufeff"):
        text = text[1:]

    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)
    print(f"[catcher_client] Received {len(rows)} catcher framing rows")
    return rows


# ── column discovery ─────────────────────────────────────────────────────────

def _find_column(row: dict, candidates: list[str]) -> str | None:
    """Find the first column name from *candidates* that exists in *row*."""
    for c in candidates:
        if c in row:
            return c
    return None


# ── persistence ──────────────────────────────────────────────────────────────

def _store_framing(season: int, records: list[dict]) -> None:
    """Upsert parsed catcher framing records into the catcher_framing table."""
    today = date.today().isoformat()
    conn = _conn()
    stored = 0
    try:
        for rec in records:
            # Resolve player_id by exact name (case-insensitive). Don't fall
            # back to LIKE %name% — a partial match could store framing data
            # against the wrong catcher (multiple "Garcia"s in the league).
            player_id = None
            player_row = conn.execute(
                "SELECT player_id FROM players WHERE name = ? LIMIT 1",
                (rec["player_name"],),
            ).fetchone()
            if not player_row:
                player_row = conn.execute(
                    "SELECT player_id FROM players WHERE LOWER(name) = LOWER(?) LIMIT 1",
                    (rec["player_name"],),
                ).fetchone()
            if player_row:
                player_id = player_row["player_id"]

            conn.execute(
                """
                INSERT INTO catcher_framing
                    (player_id, player_name, team, framing_runs,
                     framing_runs_per_game, total_pitches_framed,
                     stat_date, season)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(player_name, stat_date, season) DO UPDATE SET
                    player_id             = COALESCE(excluded.player_id, catcher_framing.player_id),
                    team                  = excluded.team,
                    framing_runs          = excluded.framing_runs,
                    framing_runs_per_game = excluded.framing_runs_per_game,
                    total_pitches_framed  = excluded.total_pitches_framed
                """,
                (
                    player_id,
                    rec["player_name"],
                    rec["team"],
                    rec["framing_runs"],
                    rec["framing_runs_per_game"],
                    rec["total_pitches_framed"],
                    today,
                    season,
                ),
            )
            stored += 1

        conn.commit()
        print(f"[catcher_client] Stored {stored} catcher framing records for {season}.")
    except Exception as exc:
        print(f"[catcher_client] ERROR storing framing data: {exc}")
        conn.rollback()
    finally:
        conn.close()


# ── public API ───────────────────────────────────────────────────────────────

def fetch_catcher_framing(season: int = 2026) -> dict:
    """Fetch catcher framing data from Baseball Savant.

    Parameters
    ----------
    season : int
        Season year (default 2026).

    Returns
    -------
    dict
        {player_name: {framing_runs, framing_rpg, team}}
        Returns empty dict on failure.
    """
    rows = _fetch_framing_csv(season)
    if not rows:
        return {}

    # Discover column names — Savant has changed these over the years.
    sample = rows[0]

    name_col = _find_column(sample, [
        "player_name", "last_name, first_name", "catcher_name",
        "name", "Name", "catcher",
    ])
    team_col = _find_column(sample, [
        "team", "team_name", "team_name_abbrev", "Team", "Tm",
    ])
    framing_runs_col = _find_column(sample, [
        "runs_extra_strikes", "framing_runs", "runs_extra_strikes_per_game",
        "tot_runs", "total_runs", "frmng_runs", "strike_rate_runs",
    ])
    framing_rpg_col = _find_column(sample, [
        "runs_extra_strikes_per_game", "framing_runs_per_game",
        "runs_per_game", "frmng_rpg",
    ])
    pitches_col = _find_column(sample, [
        "total_called_pitches", "called_pitches", "n_called_pitches",
        "pitches_called", "total_pitches", "n",
    ])

    if not name_col:
        print(f"[catcher_client] WARNING: could not identify name column. "
              f"Available columns: {list(sample.keys())}")
        return {}

    result: dict = {}
    records: list[dict] = []

    for row in rows:
        raw_name = row.get(name_col, "").strip()
        if not raw_name:
            continue
        player_name = _normalise_name(raw_name)

        team = row.get(team_col, "") if team_col else ""
        framing_runs = _safe_float(row, framing_runs_col) if framing_runs_col else None
        framing_rpg = _safe_float(row, framing_rpg_col) if framing_rpg_col else None
        total_pitches = _safe_int(row, pitches_col) if pitches_col else None

        # If we have total runs but not per-game, leave rpg as None
        # If we have per-game but not total, use per-game as framing_runs too
        if framing_runs is None and framing_rpg is not None:
            framing_runs = framing_rpg

        result[player_name] = {
            "framing_runs": framing_runs,
            "framing_rpg": framing_rpg,
            "team": team,
        }

        records.append({
            "player_name": player_name,
            "team": team,
            "framing_runs": framing_runs,
            "framing_runs_per_game": framing_rpg,
            "total_pitches_framed": total_pitches,
        })

    # Persist
    if records:
        _store_framing(season, records)

    print(f"[catcher_client] Parsed framing data for {len(result)} catchers.")
    return result


_LEAGUE_AVG_FRAMING_RPG = 0.0  # Savant centers RPG around 0 by construction
_FRAMING_ADJ_CAP = 0.5         # ±0.5 runs/game is the realistic top-of-league spread


def get_catcher_adjustment(game_id: int, team_id: int) -> float:
    """Calculate a catcher-quality adjustment for a team in a specific game.

    Returns the starting catcher's framing runs/game **vs the league average**,
    clamped to ±0.5. Top framers (Patrick Bailey, Adley Rutschman) sit around
    +1.0 RPG vs replacement; bottom-tier are around -0.7. Capping at ±0.5
    keeps the signal strong without letting any single feature dominate.

    The previous implementation compared the starting catcher to the team's
    own best framer, which had two failure modes:
    1. A team with one elite framer always scored +0.05 when he played and
       big penalties when he sat — but a team with two average framers
       always scored +0.05 regardless. The signal lost the absolute level.
    2. A backup who's actually average got penalized as if he were terrible
       just because the team's starter happened to be elite.

    Parameters
    ----------
    game_id : int
        The MLB gamePk identifier.
    team_id : int
        The team_id to evaluate.

    Returns
    -------
    float
        Adjustment in runs/game, clamped to ±0.5. Returns 0.0 when no data.
    """
    print(f"[catcher_client] Calculating catcher adjustment for game {game_id}, team {team_id}...")

    conn = _conn()
    try:
        # ── Find the starting catcher (player_id is authoritative) ──────
        catcher_row = conn.execute(
            """
            SELECT player_id, player_name
            FROM lineups
            WHERE game_id = ? AND team_id = ? AND position = 'C'
            LIMIT 1
            """,
            (game_id, team_id),
        ).fetchone()

        if not catcher_row:
            print(f"[catcher_client] No catcher found in lineup for game {game_id}, team {team_id}.")
            return 0.0

        starting_catcher_id = catcher_row["player_id"]
        starting_catcher_name = catcher_row["player_name"]

        # ── Look up framing by player_id (preferred) or exact name ─────
        framing_row = None
        if starting_catcher_id is not None:
            framing_row = conn.execute(
                """
                SELECT framing_runs, framing_runs_per_game
                FROM catcher_framing
                WHERE player_id = ?
                ORDER BY stat_date DESC
                LIMIT 1
                """,
                (starting_catcher_id,),
            ).fetchone()

        if framing_row is None:
            framing_row = conn.execute(
                """
                SELECT framing_runs, framing_runs_per_game
                FROM catcher_framing
                WHERE player_name = ?
                ORDER BY stat_date DESC
                LIMIT 1
                """,
                (starting_catcher_name,),
            ).fetchone()

        if framing_row is None:
            # Catcher hasn't qualified for the framing leaderboard yet
            # (call-up or low-PA backup). Treat as league-average rather
            # than penalize — we don't actually know they frame poorly.
            print(f"[catcher_client] {starting_catcher_name} not in framing leaderboard — assuming league average.")
            return 0.0

        # Prefer per-game; fall back to season total / 162 if missing
        rpg = framing_row["framing_runs_per_game"]
        if rpg is None and framing_row["framing_runs"] is not None:
            rpg = framing_row["framing_runs"] / 162.0

        if rpg is None:
            return 0.0

        adjustment = max(-_FRAMING_ADJ_CAP, min(_FRAMING_ADJ_CAP,
                                                 rpg - _LEAGUE_AVG_FRAMING_RPG))
        adjustment = round(adjustment, 3)
        print(f"[catcher_client] {starting_catcher_name}: framing_rpg={rpg:+.3f} "
              f"→ adjustment={adjustment:+.3f}")
        return adjustment

    except Exception as exc:
        print(f"[catcher_client] ERROR calculating catcher adjustment: {exc}")
        return 0.0
    finally:
        conn.close()


# ── CLI convenience ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python catcher_client.py framing [season]")
        print("  python catcher_client.py adjust <game_id> <team_id>")
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "framing":
        szn = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
        data = fetch_catcher_framing(szn)
        for name, stats in list(data.items())[:10]:
            print(f"  {name}: runs={stats['framing_runs']}, rpg={stats['framing_rpg']}, team={stats['team']}")
    elif cmd == "adjust":
        if len(sys.argv) < 4:
            print("Usage: python catcher_client.py adjust <game_id> <team_id>")
            sys.exit(1)
        gid = int(sys.argv[2])
        tid = int(sys.argv[3])
        adj = get_catcher_adjustment(gid, tid)
        print(f"Catcher adjustment: {adj:+.3f}")
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)
