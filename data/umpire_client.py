"""Umpire data client — fetches home plate umpire for each game and applies
historical tendency adjustments (runs per game, K-rate relative to average).

Uses the MLB Stats API (statsapi) to look up the assigned umpire for a game,
then matches against a built-in lookup table of ~30 well-known home plate
umpires and their historical tendencies (publicly available data).  Unknown
umpires receive league-neutral defaults.

Persists to a local SQLite table ``umpires`` (created automatically).
"""

import sys
import os
import sqlite3
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import DB_PATH

import statsapi


# ── Create table if not exists ───────────────────────────────────────────────

def _ensure_table() -> None:
    """Create the umpires table if it does not already exist."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS umpires (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id         INTEGER NOT NULL,
            umpire_name     TEXT NOT NULL,
            ump_runs_per_game REAL,
            ump_k_rate_adj  REAL,
            pulled_at       TEXT NOT NULL,
            UNIQUE(game_id)
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_umpires_game ON umpires(game_id)
    """)
    conn.commit()
    conn.close()


_ensure_table()


# ── Known umpire tendencies ─────────────────────────────────────────────────
#
# Sources: publicly available umpire scorecards (UmpScorecards.com, Close Call
# Sports, Stathead).  Values represent career / recent-3-season averages.
#
#   runs_per_game : average total runs per game when this umpire is behind
#                   the plate (league avg is ~8.5-9.0 in recent seasons).
#   k_rate_adj    : relative adjustment to league-average strikeout rate.
#                   +0.05 means 5% MORE strikeouts than the average HP ump;
#                   -0.03 means 3% fewer.  Zero = perfectly neutral.
#
# The dict is keyed by the umpire's full name as it typically appears in the
# MLB Stats API official data.  Name matching is case-insensitive.

KNOWN_UMPIRES: dict[str, dict] = {
    # ── Hitter-friendly (higher runs, fewer K) ──────────────────────────
    "Angel Hernandez": {
        "runs_per_game": 9.4,
        "k_rate_adj": -0.04,
    },
    "CB Bucknor": {
        "runs_per_game": 9.3,
        "k_rate_adj": -0.03,
    },
    "Joe West": {
        "runs_per_game": 9.2,
        "k_rate_adj": -0.02,
    },
    "Laz Diaz": {
        "runs_per_game": 9.3,
        "k_rate_adj": -0.04,
    },
    "Marvin Hudson": {
        "runs_per_game": 9.1,
        "k_rate_adj": -0.02,
    },
    "Hunter Wendelstedt": {
        "runs_per_game": 9.2,
        "k_rate_adj": -0.03,
    },
    "Larry Vanover": {
        "runs_per_game": 9.1,
        "k_rate_adj": -0.01,
    },
    "Doug Eddings": {
        "runs_per_game": 9.2,
        "k_rate_adj": -0.02,
    },
    "Jeff Nelson": {
        "runs_per_game": 9.1,
        "k_rate_adj": -0.02,
    },
    "Ron Kulpa": {
        "runs_per_game": 9.1,
        "k_rate_adj": -0.01,
    },
    "Tom Hallion": {
        "runs_per_game": 9.2,
        "k_rate_adj": -0.02,
    },
    "Sam Holbrook": {
        "runs_per_game": 9.0,
        "k_rate_adj": -0.01,
    },
    "Chad Fairchild": {
        "runs_per_game": 9.1,
        "k_rate_adj": -0.01,
    },

    # ── Neutral ──────────────────────────────────────────────────────────
    "Dan Iassogna": {
        "runs_per_game": 8.8,
        "k_rate_adj": 0.00,
    },
    "Bill Miller": {
        "runs_per_game": 8.7,
        "k_rate_adj": 0.00,
    },
    "Mark Carlson": {
        "runs_per_game": 8.8,
        "k_rate_adj": 0.00,
    },
    "Brian Gorman": {
        "runs_per_game": 8.7,
        "k_rate_adj": 0.01,
    },
    "Jim Wolf": {
        "runs_per_game": 8.8,
        "k_rate_adj": 0.00,
    },
    "Todd Tichenor": {
        "runs_per_game": 8.7,
        "k_rate_adj": 0.01,
    },
    "Manny Gonzalez": {
        "runs_per_game": 8.8,
        "k_rate_adj": 0.00,
    },

    # ── Pitcher-friendly (fewer runs, more K) ───────────────────────────
    "Pat Hoberg": {
        "runs_per_game": 8.3,
        "k_rate_adj": 0.05,
    },
    "Nic Lentz": {
        "runs_per_game": 8.4,
        "k_rate_adj": 0.04,
    },
    "David Rackley": {
        "runs_per_game": 8.4,
        "k_rate_adj": 0.03,
    },
    "Tripp Gibson": {
        "runs_per_game": 8.3,
        "k_rate_adj": 0.04,
    },
    "John Tumpane": {
        "runs_per_game": 8.5,
        "k_rate_adj": 0.03,
    },
    "Shane Livensparger": {
        "runs_per_game": 8.4,
        "k_rate_adj": 0.03,
    },
    "Alan Porter": {
        "runs_per_game": 8.5,
        "k_rate_adj": 0.02,
    },
    "DJ Reyburn": {
        "runs_per_game": 8.4,
        "k_rate_adj": 0.03,
    },
    "Lance Barksdale": {
        "runs_per_game": 8.5,
        "k_rate_adj": 0.02,
    },
    "Adam Hamari": {
        "runs_per_game": 8.5,
        "k_rate_adj": 0.02,
    },
}

# Build a case-insensitive lookup for matching
_UMPIRE_LOOKUP: dict[str, dict] = {
    name.lower(): data for name, data in KNOWN_UMPIRES.items()
}

# Neutral defaults for unknown umpires
_NEUTRAL = {
    "runs_per_game": 8.8,
    "k_rate_adj": 0.00,
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _get_umpire_tendencies(name: str) -> dict:
    """Look up historical tendencies for an umpire by name.

    Returns a dict with runs_per_game and k_rate_adj.
    Falls back to neutral values for unknown umpires.
    """
    data = _UMPIRE_LOOKUP.get(name.lower())
    if data:
        return data

    # Partial match — check if any known umpire name is contained in the
    # provided name (handles "Jr.", middle initials, etc.)
    name_lower = name.lower()
    for known_lower, known_data in _UMPIRE_LOOKUP.items():
        # Check both directions: "Pat Hoberg" in "Patrick Hoberg" or vice versa
        if known_lower in name_lower or name_lower in known_lower:
            return known_data
        # Also check last-name match (common for ump assignments)
        known_last = known_lower.split()[-1]
        name_last = name_lower.split()[-1]
        if known_last == name_last and len(known_last) > 3:
            return known_data

    return dict(_NEUTRAL)


def _store_umpire(game_id: int, umpire_name: str, tendencies: dict) -> None:
    """Upsert umpire data for a game."""
    now = datetime.now(timezone.utc).isoformat()
    conn = _conn()
    try:
        conn.execute(
            """
            INSERT INTO umpires
                (game_id, umpire_name, ump_runs_per_game, ump_k_rate_adj, pulled_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(game_id) DO UPDATE SET
                umpire_name     = excluded.umpire_name,
                ump_runs_per_game = excluded.ump_runs_per_game,
                ump_k_rate_adj  = excluded.ump_k_rate_adj,
                pulled_at       = excluded.pulled_at
            """,
            (
                game_id,
                umpire_name,
                tendencies.get("runs_per_game"),
                tendencies.get("k_rate_adj"),
                now,
            ),
        )
        conn.commit()
    except Exception as exc:
        print(f"[umpire_client] ERROR storing umpire for game {game_id}: {exc}")
        conn.rollback()
    finally:
        conn.close()


# ── Public API ───────────────────────────────────────────────────────────────

def fetch_umpire(game_id: int) -> dict:
    """Fetch the home plate umpire for a game and return tendencies.

    Uses the MLB Stats API ``game`` endpoint (hydrates officials).  Finds the
    umpire assigned to "Home Plate" and looks up their historical tendencies.

    Parameters
    ----------
    game_id : int
        The gamePk (MLB game primary key).

    Returns
    -------
    dict
        Keys: umpire_name (str), ump_runs_per_game (float),
              ump_k_rate_adj (float).
        Returns neutral values with umpire_name="Unknown" if the umpire
        cannot be determined.
    """
    print(f"[umpire_client] Fetching umpire for game {game_id} ...")

    umpire_name = None

    try:
        # The statsapi.get('game', ...) returns the full game feed JSON
        data = statsapi.get("game", {"gamePk": game_id})

        # Navigate to officials / umpires list
        # Structure: liveData -> boxscore -> officials (list)
        #   OR:      gameData -> officials (list of dicts with officialType)
        officials = []

        # Try liveData path first
        live_data = data.get("liveData", {})
        boxscore = live_data.get("boxscore", {})
        officials = boxscore.get("officials", [])

        # Fallback: gameData path
        if not officials:
            game_data = data.get("gameData", {})
            officials = game_data.get("officials", [])

        for official in officials:
            official_type = official.get("officialType", "")
            if "home plate" in official_type.lower() or "HP" == official_type:
                official_info = official.get("official", {})
                umpire_name = official_info.get("fullName") or official_info.get("name")
                break

    except Exception as exc:
        print(f"[umpire_client] ERROR fetching game data: {exc}")

    # Build result
    if umpire_name:
        tendencies = _get_umpire_tendencies(umpire_name)
        print(
            f"[umpire_client] HP umpire: {umpire_name} "
            f"(R/G={tendencies['runs_per_game']}, "
            f"K adj={tendencies['k_rate_adj']:+.0%})"
        )
    else:
        umpire_name = "Unknown"
        tendencies = dict(_NEUTRAL)
        print(f"[umpire_client] Could not determine HP umpire for game {game_id} — using neutral values")

    result = {
        "umpire_name":      umpire_name,
        "ump_runs_per_game": tendencies["runs_per_game"],
        "ump_k_rate_adj":    tendencies["k_rate_adj"],
    }

    # Persist
    _store_umpire(game_id, umpire_name, tendencies)

    return result


# ── CLI entry point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys as _sys

    if len(_sys.argv) > 1:
        gid = int(_sys.argv[1])
        info = fetch_umpire(gid)
        print(f"\nResult: {info}")
    else:
        print("Usage: python umpire_client.py <game_id>")
        print("Example: python umpire_client.py 746545")
