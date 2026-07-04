"""Reverse line movement detection — track odds over time and detect sharp money."""

import sys
import os
import sqlite3
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import DB_PATH


# ── helpers ──────────────────────────────────────────────────────────────────

def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ── Create table ─────────────────────────────────────────────────────────────

_init_conn = sqlite3.connect(DB_PATH)
_init_conn.execute("""
    CREATE TABLE IF NOT EXISTS odds_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        game_id INTEGER NOT NULL,
        book TEXT NOT NULL,
        market TEXT NOT NULL,
        outcome TEXT NOT NULL,
        price INTEGER NOT NULL,
        point REAL,
        pulled_at TEXT NOT NULL
    )
""")
_init_conn.execute("""
    CREATE INDEX IF NOT EXISTS idx_odds_history_game
    ON odds_history(game_id, market, outcome)
""")
_init_conn.commit()
_init_conn.close()


# ── public API ───────────────────────────────────────────────────────────────

def record_odds_snapshot(odds_rows: list[dict]) -> int:
    """Store current odds as a historical snapshot (append, never replace).

    Parameters
    ----------
    odds_rows : list[dict]
        Each dict should have: game_id, book, market, outcome, price, point, pulled_at.
        This is the same format returned by fetch_odds() in odds_client.py.

    Returns
    -------
    int
        Number of rows inserted.
    """
    if not odds_rows:
        print("[line_movement] No odds rows to record")
        return 0

    print(f"[line_movement] Recording odds snapshot ({len(odds_rows)} rows)...")

    conn = _conn()
    inserted = 0
    now = datetime.now().isoformat()

    try:
        for row in odds_rows:
            game_id = row.get("game_id")
            if game_id is None:
                continue

            conn.execute(
                """
                INSERT INTO odds_history
                    (game_id, book, market, outcome, price, point, pulled_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    game_id,
                    row.get("book", "unknown"),
                    row.get("market", ""),
                    row.get("outcome", ""),
                    int(row.get("price", 0)),
                    row.get("point"),
                    row.get("pulled_at", now),
                ),
            )
            inserted += 1

        conn.commit()
        print(f"[line_movement] Stored {inserted} odds history rows")
    except Exception as exc:
        print(f"[line_movement] ERROR recording snapshot: {exc}")
        conn.rollback()
    finally:
        conn.close()

    return inserted


def detect_line_movement(game_id: int) -> dict:
    """Detect line movement and sharp money signals for a game.

    Compares earliest odds to latest odds across each market (h2h, spreads,
    totals) to identify significant movement and classify it as sharp or
    public action.

    Parameters
    ----------
    game_id : int
        The game to analyze.

    Returns
    -------
    dict
        Keys:
        - markets: dict keyed by market name (h2h, spreads, totals), each with:
            - opening_line: dict with outcome/price/point
            - current_line: dict with outcome/price/point
            - movement: int (cents for ML, float for spreads/totals)
            - direction: str — one of "sharp_home", "sharp_away",
              "public_home", "public_away", "neutral"
            - strength: str — "strong", "moderate", "weak"
        - has_sharp_signal: bool — True if any market shows sharp action
        - summary: str — human-readable summary
    """
    print(f"[line_movement] Detecting line movement for game {game_id}...")

    conn = _conn()
    result = {
        "markets": {},
        "has_sharp_signal": False,
        "summary": "",
    }

    # Get all distinct market+outcome combos for this game
    combos = conn.execute(
        """
        SELECT DISTINCT market, outcome
        FROM odds_history
        WHERE game_id = ?
        """,
        (game_id,),
    ).fetchall()

    if not combos:
        print(f"[line_movement] No odds history for game {game_id}")
        conn.close()
        result["summary"] = "No odds history available"
        return result

    # Look up team names for this game for labelling
    game_info = conn.execute(
        """
        SELECT
            ht.name AS home_name,
            at.name AS away_name
        FROM games g
        JOIN teams ht ON ht.team_id = g.home_team_id
        JOIN teams at ON at.team_id = g.away_team_id
        WHERE g.game_id = ?
        """,
        (game_id,),
    ).fetchone()

    home_name = game_info["home_name"] if game_info else "Home"
    away_name = game_info["away_name"] if game_info else "Away"

    signals = []

    for combo in combos:
        market = combo["market"]
        outcome = combo["outcome"]

        # Get opening (earliest) line
        opening = conn.execute(
            """
            SELECT price, point, pulled_at
            FROM odds_history
            WHERE game_id = ? AND market = ? AND outcome = ?
            ORDER BY pulled_at ASC
            LIMIT 1
            """,
            (game_id, market, outcome),
        ).fetchone()

        # Get current (latest) line
        current = conn.execute(
            """
            SELECT price, point, pulled_at
            FROM odds_history
            WHERE game_id = ? AND market = ? AND outcome = ?
            ORDER BY pulled_at DESC
            LIMIT 1
            """,
            (game_id, market, outcome),
        ).fetchone()

        if not opening or not current:
            continue

        open_price = int(opening["price"])
        curr_price = int(current["price"])
        open_point = opening["point"]
        curr_point = current["point"]

        # Calculate movement based on market type
        if market == "h2h":
            # Moneyline: movement in "cents" (points of American odds)
            movement = curr_price - open_price
            movement_abs = abs(movement)
        elif market == "spreads":
            # Spreads: movement in points
            if open_point is not None and curr_point is not None:
                movement = float(curr_point) - float(open_point)
                movement_abs = abs(movement) * 10  # normalize: 0.5 point = 5 "cents"
            else:
                movement = curr_price - open_price
                movement_abs = abs(movement)
        elif market == "totals":
            # Totals: movement in points
            if open_point is not None and curr_point is not None:
                movement = float(curr_point) - float(open_point)
                movement_abs = abs(movement) * 10
            else:
                movement = curr_price - open_price
                movement_abs = abs(movement)
        else:
            movement = curr_price - open_price
            movement_abs = abs(movement)

        # Determine strength
        if movement_abs > 15:
            strength = "strong"
        elif movement_abs >= 8:
            strength = "moderate"
        else:
            strength = "weak"

        # Determine direction (sharp vs public)
        direction = "neutral"
        if market == "h2h":
            # For moneyline: if the line moves to make home MORE of a favourite
            # (price goes more negative), sharps are on home.
            # Identify which outcome is home vs away.
            is_home = (outcome == home_name)
            is_away = (outcome == away_name)

            if is_home and movement_abs >= 8:
                if movement < 0:
                    # Home price got more negative = more favoured = sharps on home
                    direction = "sharp_home"
                else:
                    # Home price got less negative = less favoured = sharps on away
                    direction = "sharp_away"
            elif is_away and movement_abs >= 8:
                if movement < 0:
                    # Away price got more negative = sharps on away
                    direction = "sharp_away"
                else:
                    direction = "sharp_home"

        elif market == "spreads":
            is_home = (outcome == home_name)
            if open_point is not None and curr_point is not None:
                point_move = float(curr_point) - float(open_point)
                if abs(point_move) >= 0.5 or movement_abs >= 8:
                    if is_home and point_move < 0:
                        direction = "sharp_home"
                    elif is_home and point_move > 0:
                        direction = "sharp_away"
                    elif not is_home and point_move < 0:
                        direction = "sharp_away"
                    elif not is_home and point_move > 0:
                        direction = "sharp_home"

        elif market == "totals":
            if open_point is not None and curr_point is not None:
                point_move = float(curr_point) - float(open_point)
                if abs(point_move) >= 0.5 or movement_abs >= 8:
                    if outcome == "Over" and point_move > 0:
                        direction = "public_home"  # public tends to bet over
                    elif outcome == "Over" and point_move < 0:
                        direction = "sharp_away"  # sharps on under
                    elif outcome == "Under" and point_move < 0:
                        direction = "sharp_home"
                    elif outcome == "Under" and point_move > 0:
                        direction = "public_away"

        market_key = f"{market}_{outcome}"
        result["markets"][market_key] = {
            "opening_line": {
                "outcome": outcome,
                "price": open_price,
                "point": open_point,
            },
            "current_line": {
                "outcome": outcome,
                "price": curr_price,
                "point": curr_point,
            },
            "movement": movement,
            "direction": direction,
            "strength": strength,
        }

        if direction.startswith("sharp") and strength in ("strong", "moderate"):
            result["has_sharp_signal"] = True
            signals.append(f"{market} {outcome}: {direction} ({strength})")

        if movement_abs >= 8:
            print(
                f"[line_movement]   {market} {outcome}: "
                f"{open_price} -> {curr_price} ({'+' if movement > 0 else ''}{movement}) "
                f"[{direction}, {strength}]"
            )

    conn.close()

    # Build summary
    if signals:
        result["summary"] = f"Sharp signals detected: {'; '.join(signals)}"
    elif result["markets"]:
        result["summary"] = "No significant sharp action detected"
    else:
        result["summary"] = "No odds history available"

    print(f"[line_movement] {result['summary']}")
    return result
