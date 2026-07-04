"""Closing Line Value (CLV) Tracker — measure whether picks beat the closing line."""

import sys
import os
import sqlite3
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import DB_PATH


# ── Create table on import ───────────────────────────────────────────────────

_init_conn = sqlite3.connect(DB_PATH)
_init_conn.executescript("""
    CREATE TABLE IF NOT EXISTS clv_records (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        pick_id INTEGER NOT NULL,
        game_id INTEGER NOT NULL,
        our_odds INTEGER NOT NULL,
        closing_odds INTEGER NOT NULL,
        our_implied REAL NOT NULL,
        closing_implied REAL NOT NULL,
        clv REAL NOT NULL,
        settled_date TEXT NOT NULL,
        UNIQUE(pick_id)
    );

    CREATE INDEX IF NOT EXISTS idx_clv_pick ON clv_records(pick_id);
    CREATE INDEX IF NOT EXISTS idx_clv_game ON clv_records(game_id);
""")
_init_conn.commit()
_init_conn.close()


# ── helpers ──────────────────────────────────────────────────────────────────

def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def american_to_implied(odds: int) -> float:
    """Convert American odds to implied probability (0.0 to 1.0).

    Parameters
    ----------
    odds : int
        American odds, e.g. -150 or +130.

    Returns
    -------
    float
        Implied probability between 0.0 and 1.0.

    Examples
    --------
    >>> american_to_implied(-150)
    0.6
    >>> american_to_implied(130)
    0.4348...
    """
    if odds == 0:
        return 0.5

    if odds < 0:
        # Favourite: implied = |odds| / (|odds| + 100)
        return abs(odds) / (abs(odds) + 100.0)
    else:
        # Underdog: implied = 100 / (odds + 100)
        return 100.0 / (odds + 100.0)


def _get_closing_odds(conn: sqlite3.Connection, game_id: int, side: str,
                       bet_type: str) -> int:
    """Find the closing odds (last recorded odds before game time) for a game/side.

    Looks up the odds_history table for the latest entry matching the game,
    market, and outcome.

    Parameters
    ----------
    conn : sqlite3.Connection
    game_id : int
    side : str
        The outcome/side of the bet (e.g. team name, "Over", "Under").
    bet_type : str
        The bet type / market (e.g. "h2h", "spreads", "totals").

    Returns
    -------
    int or None
        The closing American odds, or None if not found.
    """
    # Map common bet_type values to market names used in odds_history
    market = bet_type
    if bet_type in ("moneyline", "ml", "h2h", "money_line"):
        market = "h2h"
    elif bet_type in ("spread", "spreads", "runline", "run_line"):
        market = "spreads"
    elif bet_type in ("total", "totals", "over_under", "ou"):
        market = "totals"

    # Get the latest recorded odds for this game/market/outcome
    row = conn.execute(
        """
        SELECT price
        FROM odds_history
        WHERE game_id = ? AND market = ? AND outcome = ?
        ORDER BY pulled_at DESC
        LIMIT 1
        """,
        (game_id, market, side),
    ).fetchone()

    if row:
        return int(row["price"])

    # Fallback: try matching just game_id and outcome across all markets
    row = conn.execute(
        """
        SELECT price
        FROM odds_history
        WHERE game_id = ? AND outcome = ?
        ORDER BY pulled_at DESC
        LIMIT 1
        """,
        (game_id, side),
    ).fetchone()

    if row:
        return int(row["price"])

    return None


# ── public API ───────────────────────────────────────────────────────────────

def record_clv(pick_id: int, game_id: int, our_odds: int) -> dict:
    """Record the Closing Line Value for a settled pick.

    Finds the closing odds from odds_history, computes CLV, stores the record,
    and returns the result.

    Parameters
    ----------
    pick_id : int
        The pick ID from the picks table.
    game_id : int
        The game ID.
    our_odds : int
        The American odds at which we placed the pick.

    Returns
    -------
    dict
        Keys: pick_id, game_id, our_odds, closing_odds, our_implied,
              closing_implied, clv, settled_date.
        Returns empty dict with error key if closing odds not found.
    """
    print(f"[clv_tracker] Recording CLV for pick {pick_id}, game {game_id}...")

    conn = _conn()

    # Check if already recorded
    existing = conn.execute(
        "SELECT id FROM clv_records WHERE pick_id = ?", (pick_id,)
    ).fetchone()
    if existing:
        print(f"[clv_tracker] CLV already recorded for pick {pick_id}")
        row = conn.execute(
            "SELECT * FROM clv_records WHERE pick_id = ?", (pick_id,)
        ).fetchone()
        conn.close()
        return dict(row) if row else {}

    # Look up the pick to get side and bet_type
    pick_row = conn.execute(
        "SELECT side, bet_type FROM picks WHERE id = ?", (pick_id,)
    ).fetchone()

    if not pick_row:
        print(f"[clv_tracker] Pick {pick_id} not found in picks table")
        conn.close()
        return {"error": f"Pick {pick_id} not found"}

    side = pick_row["side"]
    bet_type = pick_row["bet_type"]

    # Find closing odds
    closing_odds = _get_closing_odds(conn, game_id, side, bet_type)

    if closing_odds is None:
        print(f"[clv_tracker] No closing odds found for game {game_id}, "
              f"side={side}, bet_type={bet_type}")
        conn.close()
        return {"error": "No closing odds found"}

    # Compute implied probabilities and CLV
    our_implied = american_to_implied(our_odds)
    closing_implied = american_to_implied(closing_odds)
    clv = round(closing_implied - our_implied, 4)

    settled_date = datetime.now().strftime("%Y-%m-%d")

    result = {
        "pick_id": pick_id,
        "game_id": game_id,
        "our_odds": our_odds,
        "closing_odds": closing_odds,
        "our_implied": round(our_implied, 4),
        "closing_implied": round(closing_implied, 4),
        "clv": clv,
        "settled_date": settled_date,
    }

    # Store in clv_records
    try:
        conn.execute(
            """
            INSERT INTO clv_records
                (pick_id, game_id, our_odds, closing_odds,
                 our_implied, closing_implied, clv, settled_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(pick_id) DO UPDATE SET
                closing_odds    = excluded.closing_odds,
                closing_implied = excluded.closing_implied,
                clv             = excluded.clv,
                settled_date    = excluded.settled_date
            """,
            (
                pick_id, game_id, our_odds, closing_odds,
                result["our_implied"], result["closing_implied"],
                clv, settled_date,
            ),
        )
        conn.commit()
        clv_sign = "+" if clv > 0 else ""
        print(f"[clv_tracker] Pick {pick_id}: our={our_odds} ({our_implied:.1%}), "
              f"close={closing_odds} ({closing_implied:.1%}), "
              f"CLV={clv_sign}{clv:.4f}")
    except Exception as exc:
        print(f"[clv_tracker] ERROR storing CLV record: {exc}")
        conn.rollback()
    finally:
        conn.close()

    return result


def get_clv_summary() -> dict:
    """Compute aggregate CLV statistics across all tracked picks.

    Returns
    -------
    dict
        Keys:
        - avg_clv: float — average CLV across all picks
        - total_picks_tracked: int — number of CLV records
        - positive_clv_pct: float — percentage of picks with positive CLV (0-100)
        - by_bet_type: dict — same stats broken down by bet_type from the picks table
    """
    print("[clv_tracker] Generating CLV summary...")

    conn = _conn()

    # Overall stats
    rows = conn.execute(
        """
        SELECT c.clv, p.bet_type
        FROM clv_records c
        JOIN picks p ON p.id = c.pick_id
        ORDER BY c.settled_date DESC
        """
    ).fetchall()

    if not rows:
        print("[clv_tracker] No CLV records found")
        conn.close()
        return {
            "avg_clv": 0.0,
            "total_picks_tracked": 0,
            "positive_clv_pct": 0.0,
            "by_bet_type": {},
        }

    total = len(rows)
    total_clv = sum(r["clv"] for r in rows)
    positive_count = sum(1 for r in rows if r["clv"] > 0)

    avg_clv = round(total_clv / total, 4) if total > 0 else 0.0
    positive_pct = round((positive_count / total) * 100, 1) if total > 0 else 0.0

    # By bet type
    by_type = {}
    for row in rows:
        bt = row["bet_type"] or "unknown"
        if bt not in by_type:
            by_type[bt] = {"clvs": [], "positive": 0}
        by_type[bt]["clvs"].append(row["clv"])
        if row["clv"] > 0:
            by_type[bt]["positive"] += 1

    by_bet_type = {}
    for bt, data in by_type.items():
        count = len(data["clvs"])
        bt_avg = round(sum(data["clvs"]) / count, 4) if count > 0 else 0.0
        bt_pos_pct = round((data["positive"] / count) * 100, 1) if count > 0 else 0.0
        by_bet_type[bt] = {
            "avg_clv": bt_avg,
            "total_picks": count,
            "positive_clv_pct": bt_pos_pct,
        }

    conn.close()

    summary = {
        "avg_clv": avg_clv,
        "total_picks_tracked": total,
        "positive_clv_pct": positive_pct,
        "by_bet_type": by_bet_type,
    }

    print(f"[clv_tracker] Summary: {total} picks tracked, "
          f"avg CLV={avg_clv:+.4f}, positive CLV={positive_pct:.1f}%")
    for bt, stats in by_bet_type.items():
        print(f"[clv_tracker]   {bt}: avg={stats['avg_clv']:+.4f}, "
              f"n={stats['total_picks']}, pos={stats['positive_clv_pct']:.1f}%")

    return summary
