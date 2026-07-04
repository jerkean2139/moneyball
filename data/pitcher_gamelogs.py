"""Pitcher game-log client — fetches recent starts and computes rolling metrics."""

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


# ── table creation ───────────────────────────────────────────────────────────

def _ensure_table() -> None:
    """Create the pitcher_game_logs table if it does not exist."""
    conn = _conn()
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS pitcher_game_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                player_id INTEGER NOT NULL,
                game_date TEXT NOT NULL,
                opponent TEXT,
                innings_pitched REAL,
                earned_runs INTEGER,
                hits INTEGER,
                strikeouts INTEGER,
                walks INTEGER,
                home_runs INTEGER,
                pitches INTEGER,
                game_era REAL,
                UNIQUE(player_id, game_date)
            );
            CREATE INDEX IF NOT EXISTS idx_pitcher_gl_player
                ON pitcher_game_logs(player_id, game_date);
        """)
        conn.commit()
    except Exception as exc:
        print(f"[pitcher_gamelogs] ERROR creating table: {exc}")
        conn.rollback()
    finally:
        conn.close()


# Run on import so the table is always available.
_ensure_table()


# ── internal helpers ─────────────────────────────────────────────────────────

def _parse_ip(val) -> float:
    """Parse innings pitched, handling the baseball .1/.2 notation.

    MLB Stats API often returns IP as a string like "6.1" meaning 6 and 1/3
    innings — NOT 6.1 decimal innings.  Convert to true decimal IP.
    """
    raw = _float(val, 0.0)
    if raw is None or raw == 0.0:
        return 0.0
    whole = int(raw)
    frac = round(raw - whole, 1)
    # .1 = 1/3 inning, .2 = 2/3 inning
    if abs(frac - 0.1) < 0.05:
        return whole + 1.0 / 3.0
    elif abs(frac - 0.2) < 0.05:
        return whole + 2.0 / 3.0
    else:
        return raw


def _compute_era(earned_runs: float, innings_pitched: float) -> float | None:
    """Compute ERA from ER and IP.  Returns None if IP is zero."""
    if innings_pitched <= 0:
        return None
    return round((earned_runs / innings_pitched) * 9.0, 3)


def _compute_k_per_9(strikeouts: int, innings_pitched: float) -> float | None:
    """Compute K/9 from K and IP.  Returns None if IP is zero."""
    if innings_pitched <= 0:
        return None
    return round((strikeouts / innings_pitched) * 9.0, 2)


def _linear_slope(values: list[float]) -> float:
    """Compute a simple linear regression slope over an ordered list of values.

    The values are in chronological order (index 0 = oldest).
    A positive slope means the metric is increasing over time.
    """
    n = len(values)
    if n < 2:
        return 0.0
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    numerator = 0.0
    denominator = 0.0
    for i, y in enumerate(values):
        numerator += (i - x_mean) * (y - y_mean)
        denominator += (i - x_mean) ** 2
    if denominator == 0:
        return 0.0
    return numerator / denominator


# ── data fetching ────────────────────────────────────────────────────────────

def _fetch_raw_gamelogs(player_id: int) -> list[dict]:
    """Fetch game-log entries from MLB Stats API.

    Returns a list of raw stat dicts ordered most-recent-first.
    """
    print(f"[pitcher_gamelogs] Fetching game logs for player {player_id}...")
    try:
        data = statsapi.player_stat_data(
            player_id, group="pitching", type="gameLog", sportId=1,
        )
    except Exception as exc:
        print(f"[pitcher_gamelogs] ERROR fetching game logs: {exc}")
        return []

    stats_list = data.get("stats", [])
    if not stats_list:
        print(f"[pitcher_gamelogs] No game-log entries found for player {player_id}.")
        return []

    # stats_list is a list of game entries; each has "date", "stats", "team",
    # "opponent", "season", etc.  The API returns them in reverse-chronological
    # order (most recent first).
    return stats_list


def _parse_game_entry(entry: dict) -> dict | None:
    """Parse one game-log entry into a normalised dict.

    Returns None if the entry cannot be parsed.
    """
    stats = entry.get("stats", {})
    if not stats:
        return None

    game_date = entry.get("date", "")
    opponent = entry.get("opponent", "")
    # Opponent can be a dict with "name" key or a string
    if isinstance(opponent, dict):
        opponent = opponent.get("name", "") or opponent.get("abbreviation", "")

    ip_raw = stats.get("inningsPitched", "0")
    ip = _parse_ip(ip_raw)

    er = _int(stats.get("earnedRuns"), 0)
    h = _int(stats.get("hits"), 0)
    k = _int(stats.get("strikeOuts"), 0)
    bb = _int(stats.get("baseOnBalls"), 0)
    hr = _int(stats.get("homeRuns"), 0)
    pitches = _int(stats.get("numberOfPitches"), None) or _int(stats.get("pitchesThrown"), None)
    game_era = _float(stats.get("era"), None)

    return {
        "game_date": game_date,
        "opponent": opponent,
        "innings_pitched": round(ip, 3),
        "earned_runs": er,
        "hits": h,
        "strikeouts": k,
        "walks": bb,
        "home_runs": hr,
        "pitches": pitches,
        "game_era": game_era,
    }


# ── persistence ──────────────────────────────────────────────────────────────

def _store_gamelogs(player_id: int, games: list[dict]) -> None:
    """Upsert parsed game-log rows into the pitcher_game_logs table."""
    conn = _conn()
    try:
        for g in games:
            conn.execute(
                """
                INSERT INTO pitcher_game_logs
                    (player_id, game_date, opponent, innings_pitched,
                     earned_runs, hits, strikeouts, walks, home_runs,
                     pitches, game_era)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(player_id, game_date) DO UPDATE SET
                    opponent        = excluded.opponent,
                    innings_pitched = excluded.innings_pitched,
                    earned_runs     = excluded.earned_runs,
                    hits            = excluded.hits,
                    strikeouts      = excluded.strikeouts,
                    walks           = excluded.walks,
                    home_runs       = excluded.home_runs,
                    pitches         = excluded.pitches,
                    game_era        = excluded.game_era
                """,
                (
                    player_id,
                    g["game_date"],
                    g["opponent"],
                    g["innings_pitched"],
                    g["earned_runs"],
                    g["hits"],
                    g["strikeouts"],
                    g["walks"],
                    g["home_runs"],
                    g["pitches"],
                    g["game_era"],
                ),
            )
        conn.commit()
        print(f"[pitcher_gamelogs] Stored {len(games)} game-log entries for player {player_id}.")
    except Exception as exc:
        print(f"[pitcher_gamelogs] ERROR storing game logs: {exc}")
        conn.rollback()
    finally:
        conn.close()


def _update_pitcher_stats(player_id: int, last_3_era: float | None,
                          last_3_k_per_9: float | None) -> None:
    """Update the existing pitcher_stats table with rolling metrics.

    Fills in the last_3_era and last_3_k_per_9 columns for the most recent
    row belonging to this player.
    """
    conn = _conn()
    try:
        conn.execute(
            """
            UPDATE pitcher_stats
            SET last_3_era     = ?,
                last_3_k_per_9 = ?
            WHERE player_id = ?
              AND stat_date = (
                  SELECT MAX(stat_date) FROM pitcher_stats WHERE player_id = ?
              )
            """,
            (last_3_era, last_3_k_per_9, player_id, player_id),
        )
        conn.commit()
        print(f"[pitcher_gamelogs] Updated pitcher_stats for player {player_id}: "
              f"last_3_era={last_3_era}, last_3_k_per_9={last_3_k_per_9}")
    except Exception as exc:
        print(f"[pitcher_gamelogs] ERROR updating pitcher_stats: {exc}")
        conn.rollback()
    finally:
        conn.close()


# ── public API ───────────────────────────────────────────────────────────────

def fetch_pitcher_gamelogs(player_id: int, num_games: int = 5) -> dict:
    """Fetch the last *num_games* game logs for a starting pitcher and compute
    rolling metrics.

    Parameters
    ----------
    player_id : int
        MLB player identifier.
    num_games : int
        Number of recent games to retrieve (default 5).

    Returns
    -------
    dict
        Keys:
        - last_3_era:      ERA over the last 3 starts
        - last_3_k_per_9:  K/9 over the last 3 starts
        - last_5_era:      ERA over the last 5 starts
        - last_5_k_per_9:  K/9 over the last 5 starts
        - trend:           "improving", "declining", or "stable"
        - games:           list[dict] of individual game entries (most recent first)

    On failure returns a dict with None values and an empty games list.
    """
    default = {
        "last_3_era": None,
        "last_3_k_per_9": None,
        "last_5_era": None,
        "last_5_k_per_9": None,
        "trend": "stable",
        "games": [],
    }

    # ── Fetch raw game-log data ──────────────────────────────────────────
    raw_entries = _fetch_raw_gamelogs(player_id)
    if not raw_entries:
        return default

    # ── Parse entries (most recent first) ────────────────────────────────
    parsed: list[dict] = []
    for entry in raw_entries:
        game = _parse_game_entry(entry)
        if game is not None:
            parsed.append(game)
        if len(parsed) >= num_games:
            break

    if not parsed:
        print(f"[pitcher_gamelogs] Could not parse any game-log entries for player {player_id}.")
        return default

    print(f"[pitcher_gamelogs] Parsed {len(parsed)} game entries for player {player_id}.")

    # ── Store to DB ──────────────────────────────────────────────────────
    _store_gamelogs(player_id, parsed)

    # ── Compute rolling stats ────────────────────────────────────────────
    # Last 3 starts
    last_3 = parsed[:3]
    last_3_ip = sum(g["innings_pitched"] for g in last_3)
    last_3_er = sum(g["earned_runs"] for g in last_3)
    last_3_k = sum(g["strikeouts"] for g in last_3)
    last_3_era = _compute_era(last_3_er, last_3_ip)
    last_3_k_per_9 = _compute_k_per_9(last_3_k, last_3_ip)

    # Last 5 starts (or however many we have up to 5)
    last_5 = parsed[:5]
    last_5_ip = sum(g["innings_pitched"] for g in last_5)
    last_5_er = sum(g["earned_runs"] for g in last_5)
    last_5_k = sum(g["strikeouts"] for g in last_5)
    last_5_era = _compute_era(last_5_er, last_5_ip)
    last_5_k_per_9 = _compute_k_per_9(last_5_k, last_5_ip)

    # ── Trend analysis ───────────────────────────────────────────────────
    # Use per-game ERA values in chronological order (oldest → newest).
    # If we don't have a per-game ERA, compute it from ER/IP for that start.
    trend = "stable"
    if len(last_5) >= 3:
        era_values: list[float] = []
        for g in reversed(last_5):  # oldest first
            g_era = _compute_era(g["earned_runs"], g["innings_pitched"])
            if g_era is not None:
                era_values.append(g_era)

        if len(era_values) >= 3:
            slope = _linear_slope(era_values)
            # A negative slope means ERA is going DOWN → improving
            # Threshold: ~0.3 per start is meaningful
            if slope < -0.3:
                trend = "improving"
            elif slope > 0.3:
                trend = "declining"
            else:
                trend = "stable"

    # ── Update pitcher_stats table ───────────────────────────────────────
    _update_pitcher_stats(player_id, last_3_era, last_3_k_per_9)

    # ── Build result ─────────────────────────────────────────────────────
    result = {
        "last_3_era": last_3_era,
        "last_3_k_per_9": last_3_k_per_9,
        "last_5_era": last_5_era,
        "last_5_k_per_9": last_5_k_per_9,
        "trend": trend,
        "games": parsed,
    }

    print(
        f"[pitcher_gamelogs] Player {player_id}: "
        f"L3 ERA={last_3_era}, L3 K/9={last_3_k_per_9}, "
        f"L5 ERA={last_5_era}, L5 K/9={last_5_k_per_9}, "
        f"trend={trend}"
    )

    return result


# ── CLI convenience ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json

    if len(sys.argv) < 2:
        print("Usage: python pitcher_gamelogs.py <player_id> [num_games]")
        sys.exit(1)

    pid = int(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    result = fetch_pitcher_gamelogs(pid, n)
    print(json.dumps(result, indent=2, default=str))
