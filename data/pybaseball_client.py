"""FanGraphs advanced-metrics client using pybaseball with file-based caching."""

import sys
import os
import json
import sqlite3
import time
from datetime import datetime, date

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import DB_PATH

CACHE_DIR = "/tmp/moneyball_cache"
CACHE_TTL_HOURS = 12


# ── Cache helpers ─────────────────────────────────────────────────────────────

def _cache_path(key: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"{key}.json")


def _cache_get(key: str):
    """Return cached data if fresh (within CACHE_TTL_HOURS), else None."""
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


# ── Safe value extractor ──────────────────────────────────────────────────────

def _safe_float(row, col):
    """Safely extract a float from a pandas Series/dict row. Returns None on NaN/missing."""
    try:
        val = row.get(col) if hasattr(row, "get") else row[col]
        if val is None:
            return None
        # NaN check works for both float('nan') and numpy nan
        if isinstance(val, float) and val != val:
            return None
        return float(val)
    except (KeyError, TypeError, ValueError):
        return None


# ── Pitcher advanced stats ────────────────────────────────────────────────────

def fetch_pitcher_advanced(season: int = 2026) -> dict:
    """Fetch advanced pitching stats from FanGraphs via pybaseball.

    Uses pybaseball.pitching_stats(season, qual=0) to retrieve all pitchers.
    Returns a dict mapping pitcher name → {fip, xfip, siera, k_pct, bb_pct,
    hard_hit_pct, barrel_pct}.

    Results are cached in /tmp/moneyball_cache for CACHE_TTL_HOURS hours.
    On network/scraping failure (e.g. FanGraphs 403) returns {}.
    """
    cache_key = f"pitching_advanced_{season}"
    cached = _cache_get(cache_key)
    if cached is not None:
        print(f"  Using cached pitching_advanced for {season}")
        return cached

    try:
        from pybaseball import pitching_stats
        # qual=0 → include all pitchers regardless of IP threshold
        df = pitching_stats(season, qual=0)
        result = {}
        for _, row in df.iterrows():
            name = row.get("Name", "")
            if not name:
                continue
            result[name] = {
                "fip":          _safe_float(row, "FIP"),
                "xfip":         _safe_float(row, "xFIP"),
                "siera":        _safe_float(row, "SIERA"),
                "k_pct":        _safe_float(row, "K%"),
                "bb_pct":       _safe_float(row, "BB%"),
                # Fangraphs column names for Statcast-era hard-hit metrics
                "hard_hit_pct": _safe_float(row, "HardHit%") or _safe_float(row, "Hard%"),
                "barrel_pct":   _safe_float(row, "Barrel%"),
            }
        _cache_set(cache_key, result)
        print(f"  Fetched {len(result)} pitchers from FanGraphs")
        return result

    except Exception as exc:
        print(f"  pybaseball pitching error: {exc}")
        return {}


# ── Team batting advanced stats ───────────────────────────────────────────────

def fetch_batting_advanced(season: int = 2026) -> dict:
    """Fetch advanced team batting stats from FanGraphs.

    Uses pybaseball.team_batting(season) (wraps FangraphsTeamBattingDataTable).
    Returns a dict mapping team abbreviation → {woba, wrc_plus, iso, babip,
    k_pct, bb_pct}.

    The FanGraphs team-batting endpoint returns a "Team" column with full city
    names (e.g. "Yankees") rather than abbreviations; both the full name and a
    best-effort abbreviation are used as keys so callers can look up by either.

    Results are cached for CACHE_TTL_HOURS hours.  On failure returns {}.
    """
    cache_key = f"batting_advanced_{season}"
    cached = _cache_get(cache_key)
    if cached is not None:
        print(f"  Using cached batting_advanced for {season}")
        return cached

    try:
        from pybaseball import team_batting
        df = team_batting(season)
        result = {}
        for _, row in df.iterrows():
            # FanGraphs team-batting table uses "Team" as the team identifier.
            team = (
                row.get("Team")
                or row.get("teamIDfg")
                or row.get("team")
                or ""
            )
            if not team:
                continue
            stats = {
                "woba":    _safe_float(row, "wOBA"),
                "wrc_plus": _safe_float(row, "wRC+"),
                "iso":     _safe_float(row, "ISO"),
                "babip":   _safe_float(row, "BABIP"),
                "k_pct":   _safe_float(row, "K%"),
                "bb_pct":  _safe_float(row, "BB%"),
            }
            result[team] = stats

        _cache_set(cache_key, result)
        print(f"  Fetched {len(result)} teams from FanGraphs batting")
        return result

    except Exception as exc:
        print(f"  pybaseball batting error: {exc}")
        return {}
