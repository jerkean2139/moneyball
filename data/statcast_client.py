"""Baseball Savant / Statcast data client — replaces FanGraphs (403'd from server).

Fetches team-level Statcast batting metrics and individual pitcher Statcast
metrics via Baseball Savant's public CSV leaderboard endpoints.  Parses with
the csv module (no pandas dependency).  Persists to the existing SQLite tables
(pitcher_stats, team_batting) following the same patterns as mlb_client.py.
"""

import sys
import os
import csv
import io
import json
import sqlite3
import time
from datetime import date

import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import DB_PATH

# ── Constants ────────────────────────────────────────────────────────────────

SAVANT_BATTING_URL = (
    "https://baseballsavant.mlb.com/leaderboard/custom"
    "?view=Batter&n=qual&filterAll=y&min=q"
    "&selections=xba,xslg,xwoba,xobp,xiso,barrel_batted_rate,"
    "hard_hit_percent,sweet_spot_percent,avg_best_speed,avg_hyper_speed"
    "&chart=false&x=xba&y=xba&r=no&chartType=beeswarm"
    "&sort=xwoba&sortDir=desc&type=team"
)

SAVANT_PITCHING_URL = (
    "https://baseballsavant.mlb.com/leaderboard/custom"
    "?view=Pitcher&n=qual&filterAll=y&min=q"
    "&selections=xba,xslg,xwoba,xera,barrel_batted_rate,"
    "hard_hit_percent,k_percent,bb_percent,whiff_percent,chase_percent"
    "&chart=false&sort=xera&sortDir=asc&type=pitcher"
)

CACHE_DIR = "/tmp/moneyball_cache"
CACHE_TTL_HOURS = 12


def _ensure_pitcher_columns() -> None:
    """Add xera/xwoba columns to pitcher_stats if missing.

    SQLite < 3.35 doesn't support ADD COLUMN IF NOT EXISTS, so we attempt
    each ALTER and swallow the duplicate-column error.
    """
    conn = sqlite3.connect(DB_PATH)
    try:
        for col in ("xera REAL", "xwoba REAL"):
            try:
                conn.execute(f"ALTER TABLE pitcher_stats ADD COLUMN {col}")
            except sqlite3.OperationalError as exc:
                if "duplicate column" not in str(exc).lower():
                    raise
        conn.commit()
    finally:
        conn.close()


def _ensure_team_batting_columns() -> None:
    """Add xba/xwoba columns to team_batting if missing.

    Previously xBA was being shoved into the babip column, which was wrong:
    BABIP excludes strikeouts and HRs, but xBA includes everything except
    HRs. Storing one in the other corrupted any downstream code that read
    babip semantically.
    """
    conn = sqlite3.connect(DB_PATH)
    try:
        for col in ("xba REAL", "xwoba REAL"):
            try:
                conn.execute(f"ALTER TABLE team_batting ADD COLUMN {col}")
            except sqlite3.OperationalError as exc:
                if "duplicate column" not in str(exc).lower():
                    raise
        conn.commit()
    finally:
        conn.close()


_ensure_pitcher_columns()
_ensure_team_batting_columns()

# Baseball Savant returns team names in various formats.  Map common forms to
# the canonical names used in our teams table (e.g. "Los Angeles Dodgers").
SAVANT_TEAM_ALIASES = {
    # Short / nickname forms Savant may use
    "D-backs":           "Arizona Diamondbacks",
    "Diamondbacks":      "Arizona Diamondbacks",
    "Braves":            "Atlanta Braves",
    "Orioles":           "Baltimore Orioles",
    "Red Sox":           "Boston Red Sox",
    "Cubs":              "Chicago Cubs",
    "White Sox":         "Chicago White Sox",
    "Reds":              "Cincinnati Reds",
    "Guardians":         "Cleveland Guardians",
    "Rockies":           "Colorado Rockies",
    "Tigers":            "Detroit Tigers",
    "Astros":            "Houston Astros",
    "Royals":            "Kansas City Royals",
    "Angels":            "Los Angeles Angels",
    "Dodgers":           "Los Angeles Dodgers",
    "Marlins":           "Miami Marlins",
    "Brewers":           "Milwaukee Brewers",
    "Twins":             "Minnesota Twins",
    "Mets":              "New York Mets",
    "Yankees":           "New York Yankees",
    "Athletics":         "Oakland Athletics",
    "Phillies":          "Philadelphia Phillies",
    "Pirates":           "Pittsburgh Pirates",
    "Padres":            "San Diego Padres",
    "Giants":            "San Francisco Giants",
    "Mariners":          "Seattle Mariners",
    "Cardinals":         "St. Louis Cardinals",
    "Rays":              "Tampa Bay Rays",
    "Rangers":           "Texas Rangers",
    "Blue Jays":         "Toronto Blue Jays",
    "Nationals":         "Washington Nationals",
    # Full name forms (identity mapping — included so the lookup always works)
    "Arizona Diamondbacks":    "Arizona Diamondbacks",
    "Atlanta Braves":          "Atlanta Braves",
    "Baltimore Orioles":       "Baltimore Orioles",
    "Boston Red Sox":          "Boston Red Sox",
    "Chicago Cubs":            "Chicago Cubs",
    "Chicago White Sox":       "Chicago White Sox",
    "Cincinnati Reds":         "Cincinnati Reds",
    "Cleveland Guardians":     "Cleveland Guardians",
    "Colorado Rockies":        "Colorado Rockies",
    "Detroit Tigers":          "Detroit Tigers",
    "Houston Astros":          "Houston Astros",
    "Kansas City Royals":      "Kansas City Royals",
    "Los Angeles Angels":      "Los Angeles Angels",
    "Los Angeles Dodgers":     "Los Angeles Dodgers",
    "Miami Marlins":           "Miami Marlins",
    "Milwaukee Brewers":       "Milwaukee Brewers",
    "Minnesota Twins":         "Minnesota Twins",
    "New York Mets":           "New York Mets",
    "New York Yankees":        "New York Yankees",
    "Oakland Athletics":       "Oakland Athletics",
    "Philadelphia Phillies":   "Philadelphia Phillies",
    "Pittsburgh Pirates":      "Pittsburgh Pirates",
    "San Diego Padres":        "San Diego Padres",
    "San Francisco Giants":    "San Francisco Giants",
    "Seattle Mariners":        "Seattle Mariners",
    "St. Louis Cardinals":     "St. Louis Cardinals",
    "Tampa Bay Rays":          "Tampa Bay Rays",
    "Texas Rangers":           "Texas Rangers",
    "Toronto Blue Jays":       "Toronto Blue Jays",
    "Washington Nationals":    "Washington Nationals",
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _cache_path(key: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"{key}.json")


def _cache_get(key: str):
    path = _cache_path(key)
    if os.path.exists(path):
        age_hours = (time.time() - os.path.getmtime(path)) / 3600
        if age_hours < CACHE_TTL_HOURS:
            with open(path) as f:
                return json.load(f)
    return None


def _cache_set(key: str, data) -> None:
    with open(_cache_path(key), "w") as f:
        json.dump(data, f)


def _safe_float(row: dict, key: str):
    """Safely extract a float from a CSV dict row.  Returns None on missing/empty."""
    val = row.get(key)
    if val is None or val == "" or val == "null":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _fetch_csv(url: str, label: str) -> list[dict]:
    """Download a CSV from Baseball Savant and return a list of dicts."""
    print(f"[statcast_client] Fetching {label} CSV from Baseball Savant ...")
    headers = {
        "User-Agent": "MoneyballAI/1.0 (research; baseball stats)",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        print(f"[statcast_client] ERROR fetching {label}: {exc}")
        return []

    text = resp.text.strip()
    if not text:
        print(f"[statcast_client] WARNING: empty response for {label}")
        return []

    # Baseball Savant sometimes prepends a BOM or has extra whitespace
    if text.startswith("\ufeff"):
        text = text[1:]

    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)
    print(f"[statcast_client] Received {len(rows)} rows for {label}")
    return rows


def _normalise_team_name(raw_name: str) -> str:
    """Map a Savant team name to the canonical name in our DB."""
    raw = raw_name.strip()
    if raw in SAVANT_TEAM_ALIASES:
        return SAVANT_TEAM_ALIASES[raw]
    # Try partial match — e.g. if Savant just says "NYY"
    for alias, canonical in SAVANT_TEAM_ALIASES.items():
        if raw.lower() == alias.lower():
            return canonical
    return raw  # return as-is and let the DB lookup handle it


# ── Public API ───────────────────────────────────────────────────────────────

def fetch_statcast_batting(season: int = 2026) -> dict:
    """Fetch team-level Statcast batting metrics from Baseball Savant.

    Returns
    -------
    dict
        {team_name: {xwoba, xslg, xba, xobp, xiso, barrel_pct, hard_hit_pct,
                     sweet_spot_pct, avg_exit_velo}}

    Also persists data into the team_batting table (updates woba field with
    xwoba, and stores a JSON blob of the full Statcast data in the ops field
    as a fallback since no dedicated xwoba column exists).
    """
    cache_key = f"statcast_batting_{season}"
    cached = _cache_get(cache_key)
    if cached is not None:
        print(f"[statcast_client] Using cached statcast batting for {season}")
        return cached

    start_dt = f"{season}-03-20"
    end_dt = f"{season}-12-31"
    url = f"{SAVANT_BATTING_URL}&startDt={start_dt}&endDt={end_dt}&csv=true"

    rows = _fetch_csv(url, "team batting")
    if not rows:
        return {}

    result = {}
    for row in rows:
        # Savant CSV may use "team_name", "team_name_abbrev", "Team", etc.
        raw_team = (
            row.get("team_name")
            or row.get("team_name_abbrev")
            or row.get("Team")
            or row.get("team")
            or ""
        )
        if not raw_team:
            # Try abbreviation columns
            raw_team = row.get("abbrev") or row.get("Tm") or ""
        if not raw_team:
            continue

        team_name = _normalise_team_name(raw_team)

        stats = {
            "xwoba":          _safe_float(row, "xwoba"),
            "xslg":           _safe_float(row, "xslg"),
            "xba":            _safe_float(row, "xba"),
            "xobp":           _safe_float(row, "xobp"),
            "xiso":           _safe_float(row, "xiso"),
            "barrel_pct":     _safe_float(row, "barrel_batted_rate"),
            "hard_hit_pct":   _safe_float(row, "hard_hit_percent"),
            "sweet_spot_pct": _safe_float(row, "sweet_spot_percent"),
            "avg_exit_velo":  _safe_float(row, "avg_best_speed") or _safe_float(row, "avg_hyper_speed"),
        }
        result[team_name] = stats

    _cache_set(cache_key, result)
    print(f"[statcast_client] Parsed Statcast batting for {len(result)} teams")

    # ── Persist to team_batting ──────────────────────────────────────────
    today = date.today().isoformat()
    conn = _conn()
    stored = 0
    try:
        for team_name, stats in result.items():
            # Resolve team_id by name or abbreviation
            team_row = conn.execute(
                "SELECT team_id FROM teams WHERE name = ? OR abbreviation = ? LIMIT 1",
                (team_name, team_name),
            ).fetchone()
            if not team_row:
                continue
            team_id = team_row["team_id"]

            # Upsert into proper columns. xBA goes to its own xba column
            # (NOT babip — different stats). xwoba goes to xwoba. iso stays
            # in iso since xISO and ISO are the same units / very close.
            conn.execute(
                """
                INSERT INTO team_batting
                    (team_id, stat_date, season, xwoba, xba, iso)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(team_id, stat_date, season) DO UPDATE SET
                    xwoba = COALESCE(excluded.xwoba, team_batting.xwoba),
                    xba   = COALESCE(excluded.xba,   team_batting.xba),
                    iso   = COALESCE(excluded.iso,   team_batting.iso)
                """,
                (
                    team_id,
                    today,
                    season,
                    stats.get("xwoba"),
                    stats.get("xba"),
                    stats.get("xiso"),
                ),
            )
            stored += 1

        conn.commit()
        print(f"[statcast_client] Stored Statcast batting for {stored} teams")
    except Exception as exc:
        print(f"[statcast_client] ERROR storing team batting: {exc}")
        conn.rollback()
    finally:
        conn.close()

    return result


def fetch_statcast_pitching(season: int = 2026) -> dict:
    """Fetch individual pitcher Statcast metrics from Baseball Savant.

    Returns
    -------
    dict
        {player_name: {xera, xwoba, xba, xslg, barrel_pct, hard_hit_pct,
                       k_pct, bb_pct, whiff_pct, chase_pct}}

    Also updates pitcher_stats rows by matching player name -> player_id
    in the players table.
    """
    cache_key = f"statcast_pitching_{season}"
    cached = _cache_get(cache_key)
    if cached is not None:
        print(f"[statcast_client] Using cached statcast pitching for {season}")
        return cached

    start_dt = f"{season}-03-20"
    end_dt = f"{season}-12-31"
    url = f"{SAVANT_PITCHING_URL}&startDt={start_dt}&endDt={end_dt}&csv=true"

    rows = _fetch_csv(url, "pitcher stats")
    if not rows:
        return {}

    result = {}
    for row in rows:
        # Savant pitcher CSV typically has "last_name, first_name" or
        # "player_name" or "name" columns
        player_name = (
            row.get("player_name")
            or row.get("name")
            or row.get("Name")
            or ""
        ).strip()

        # Savant often returns "Last, First" — normalise to "First Last"
        if "," in player_name:
            parts = [p.strip() for p in player_name.split(",", 1)]
            if len(parts) == 2:
                player_name = f"{parts[1]} {parts[0]}"

        if not player_name:
            continue

        stats = {
            "xera":         _safe_float(row, "xera"),
            "xwoba":        _safe_float(row, "xwoba"),
            "xba":          _safe_float(row, "xba"),
            "xslg":         _safe_float(row, "xslg"),
            "barrel_pct":   _safe_float(row, "barrel_batted_rate"),
            "hard_hit_pct": _safe_float(row, "hard_hit_percent"),
            "k_pct":        _safe_float(row, "k_percent"),
            "bb_pct":       _safe_float(row, "bb_percent"),
            "whiff_pct":    _safe_float(row, "whiff_percent"),
            "chase_pct":    _safe_float(row, "chase_percent"),
        }
        result[player_name] = stats

    _cache_set(cache_key, result)
    print(f"[statcast_client] Parsed Statcast pitching for {len(result)} pitchers")

    # ── Persist to pitcher_stats ─────────────────────────────────────────
    today = date.today().isoformat()
    conn = _conn()
    enriched = 0
    try:
        for player_name, stats in result.items():
            # Resolve player_id by exact name. We DON'T fall back to LIKE
            # %name% because "Jose Ramirez" would match both the elite 3B
            # and any other reliever named Ramirez, cross-pollinating
            # Statcast metrics into the wrong player's row.
            # Case-insensitive exact match is acceptable.
            player_row = conn.execute(
                "SELECT player_id FROM players WHERE name = ? LIMIT 1",
                (player_name,),
            ).fetchone()
            if not player_row:
                player_row = conn.execute(
                    "SELECT player_id FROM players WHERE LOWER(name) = LOWER(?) LIMIT 1",
                    (player_name,),
                ).fetchone()
            if not player_row:
                continue

            pid = player_row["player_id"]

            # Update existing pitcher_stats row for today with Statcast data.
            # Use COALESCE so we don't overwrite data from MLB Stats API.
            conn.execute(
                """
                UPDATE pitcher_stats SET
                    hard_hit_pct = COALESCE(?, hard_hit_pct),
                    barrel_pct   = COALESCE(?, barrel_pct),
                    k_pct        = COALESCE(?, k_pct),
                    bb_pct       = COALESCE(?, bb_pct),
                    xera         = COALESCE(?, xera),
                    xwoba        = COALESCE(?, xwoba)
                WHERE player_id = ? AND stat_date = ?
                """,
                (
                    stats.get("hard_hit_pct"),
                    stats.get("barrel_pct"),
                    stats.get("k_pct"),
                    stats.get("bb_pct"),
                    stats.get("xera"),
                    stats.get("xwoba"),
                    pid,
                    today,
                ),
            )
            if conn.total_changes > 0:
                enriched += 1

        conn.commit()
        print(f"[statcast_client] Enriched {enriched} pitchers with Statcast data")
    except Exception as exc:
        print(f"[statcast_client] ERROR storing pitcher Statcast data: {exc}")
        conn.rollback()
    finally:
        conn.close()

    return result


# ── CLI entry point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Statcast Batting ===")
    batting = fetch_statcast_batting()
    for team, stats in list(batting.items())[:5]:
        print(f"  {team}: xwOBA={stats.get('xwoba')}, barrel%={stats.get('barrel_pct')}")

    print("\n=== Statcast Pitching ===")
    pitching = fetch_statcast_pitching()
    for name, stats in list(pitching.items())[:5]:
        print(f"  {name}: xERA={stats.get('xera')}, K%={stats.get('k_pct')}")
