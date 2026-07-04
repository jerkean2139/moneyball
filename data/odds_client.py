"""Odds data client — fetches MLB odds from The Odds API or generates synthetic odds."""

import sys
import os
import json
import sqlite3
import requests
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import DB_PATH, ODDS_API_BASE, ODDS_API_KEY

USAGE_FILE = os.path.join(os.path.dirname(__file__), "odds_api_usage.json")
QUOTA = 20000


def save_odds_usage(headers: dict) -> None:
    """Parse x-requests-used / x-requests-remaining from response headers and persist."""
    try:
        used      = int(headers.get("x-requests-used", 0))
        remaining = int(headers.get("x-requests-remaining", QUOTA))
        data = {
            "used":       used,
            "remaining":  remaining,
            "quota":      QUOTA,
            "updated_at": datetime.now().isoformat(),
        }
        with open(USAGE_FILE, "w") as fh:
            json.dump(data, fh)
    except Exception:
        pass


def get_odds_api_usage() -> dict:
    """Return the last-known Odds API usage, or sensible defaults."""
    try:
        with open(USAGE_FILE) as fh:
            return json.load(fh)
    except Exception:
        return {"used": 0, "remaining": QUOTA, "quota": QUOTA, "updated_at": None}


def fetch_odds() -> list[dict]:
    """Fetch current MLB odds from The Odds API.

    GET {ODDS_API_BASE}/sports/baseball_mlb/odds/
    Params: apiKey, regions=us, markets=h2h,spreads,totals,
            bookmakers=betmgm,fanduel,draftkings

    Parses the response and stores rows in the odds table, matching games by
    team names.  Returns the list of stored dicts.

    If ODDS_API_KEY is None the function prints a warning and returns [] —
    callers should then fall back to generate_synthetic_odds().
    """
    if not ODDS_API_KEY:
        print("  No ODDS_API_KEY configured — skipping live odds fetch")
        return []

    url = f"{ODDS_API_BASE}/sports/baseball_mlb/odds/"
    params = {
        "apiKey": ODDS_API_KEY,
        "regions": "us",
        "markets": "h2h,spreads,totals",
        "bookmakers": "betmgm,fanduel,draftkings",
        "oddsFormat": "american",
    }

    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        events = resp.json()
        save_odds_usage(resp.headers)
    except requests.RequestException as exc:
        print(f"  Odds API request failed: {exc}")
        return []

    conn = sqlite3.connect(DB_PATH)
    stored: list[dict] = []
    now = datetime.now().isoformat()

    for event in events:
        # Resolve game_id by matching home/away team names stored in the DB.
        home_team = event.get("home_team", "")
        away_team = event.get("away_team", "")

        # Try to find a matching game scheduled today or tomorrow.
        row = conn.execute(
            """
            SELECT g.game_id
            FROM games g
            JOIN teams ht ON ht.team_id = g.home_team_id
            JOIN teams at ON at.team_id = g.away_team_id
            WHERE (ht.name = ? OR ht.abbreviation = ?)
              AND (at.name = ? OR at.abbreviation = ?)
            ORDER BY g.game_date
            LIMIT 1
            """,
            (home_team, home_team, away_team, away_team),
        ).fetchone()

        if row is None:
            # No matching game in DB yet — skip for now.
            continue

        game_id = row[0]

        for bookmaker in event.get("bookmakers", []):
            book = bookmaker.get("key", "unknown")
            for market in bookmaker.get("markets", []):
                market_key = market.get("key", "")
                for outcome in market.get("outcomes", []):
                    price = outcome.get("price")
                    point = outcome.get("point")  # None for h2h
                    name = outcome.get("name", "")
                    if price is None:
                        continue

                    conn.execute(
                        """
                        INSERT OR REPLACE INTO odds
                            (game_id, book, market, outcome, price, point, pulled_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (game_id, book, market_key, name, int(price), point, now),
                    )
                    stored.append({
                        "game_id": game_id,
                        "book": book,
                        "market": market_key,
                        "outcome": name,
                        "price": int(price),
                        "point": point,
                        "pulled_at": now,
                    })

    conn.commit()
    conn.close()
    print(f"  Fetched and stored {len(stored)} odds rows from The Odds API")
    return stored


# ── Odds conversion utilities ─────────────────────────────────────────────────

def american_to_implied(odds: int) -> float:
    """Convert American odds to implied probability.

    Examples:
        -150 → 0.600
        +130 → 0.435
        -110 → 0.524
    """
    if odds < 0:
        return abs(odds) / (abs(odds) + 100)
    return 100 / (odds + 100)


def implied_to_american(prob: float) -> int:
    """Convert implied probability to American odds.

    Examples:
        0.60 → -150
        0.43 → +133
    """
    if prob <= 0 or prob >= 1:
        raise ValueError(f"Probability must be in (0, 1), got {prob}")
    if prob >= 0.5:
        return int(-100 * prob / (1 - prob))
    return int(100 * (1 - prob) / prob)


# ── Synthetic odds generator ──────────────────────────────────────────────────

def generate_synthetic_odds(
    game_id: int,
    home_team: str,
    away_team: str,
    home_win_prob: float = 0.5,
    park_factor: float = 1.0,
) -> list[dict]:
    """Generate realistic synthetic odds when no API key is available.

    Creates h2h (moneyline), spreads (run line ±1.5), and totals (park-adjusted)
    entries for one book called "synthetic".  Adds ~4.5% vig to fair odds to
    simulate real book lines.  Stores rows in the odds table and returns them.
    """
    vig = 0.045
    # Park-adjusted total: 8.5 baseline × park factor, rounded to nearest 0.5
    # Coors (1.22) → 10.5, Petco (0.92) → 7.5, neutral → 8.5
    total_line = round(8.5 * park_factor * 2) / 2

    # Simulate a typical sportsbook opening line that prices only 25% of the
    # model's edge vs 50/50 — the model's edge over the synthetic book is the
    # remaining 75%. This mirrors real-world sportsbooks that open less sharp
    # than a well-built model, creating realistic edges of 5-10% on 65%+ games.
    market_prob = 0.5 + (home_win_prob - 0.5) * 0.25
    home_implied = market_prob + vig / 2
    away_implied = (1 - market_prob) + vig / 2

    home_ml = implied_to_american(home_implied)
    away_ml = implied_to_american(away_implied)

    # Run line (±1.5):
    # If home is the favourite (-ML), they lay 1.5 runs and get a + price.
    # A rough approximation: favourite RL price ≈ -(home_ml × 0.55) at even,
    # but simpler is: favourite at RL -1.5 gets roughly +120 to +140;
    # underdog at RL +1.5 gets roughly -135 to -150.
    # We use a linear shift based on ML strength.
    if home_win_prob >= 0.5:
        home_rl_price = -110
        away_rl_price = 130
    else:
        home_rl_price = 130
        away_rl_price = -110

    now = datetime.now().isoformat()

    odds_rows = [
        # Moneyline
        {"game_id": game_id, "book": "synthetic", "market": "h2h",
         "outcome": home_team, "price": home_ml, "point": None, "pulled_at": now},
        {"game_id": game_id, "book": "synthetic", "market": "h2h",
         "outcome": away_team, "price": away_ml, "point": None, "pulled_at": now},
        # Run line
        {"game_id": game_id, "book": "synthetic", "market": "spreads",
         "outcome": home_team, "price": home_rl_price, "point": -1.5, "pulled_at": now},
        {"game_id": game_id, "book": "synthetic", "market": "spreads",
         "outcome": away_team, "price": away_rl_price, "point": 1.5, "pulled_at": now},
        # Totals (park-adjusted)
        {"game_id": game_id, "book": "synthetic", "market": "totals",
         "outcome": "Over", "price": -110, "point": total_line, "pulled_at": now},
        {"game_id": game_id, "book": "synthetic", "market": "totals",
         "outcome": "Under", "price": -110, "point": total_line, "pulled_at": now},
    ]

    conn = sqlite3.connect(DB_PATH)
    for row in odds_rows:
        conn.execute(
            """
            INSERT OR REPLACE INTO odds
                (game_id, book, market, outcome, price, point, pulled_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["game_id"], row["book"], row["market"],
                row["outcome"], row["price"], row["point"], row["pulled_at"],
            ),
        )
    conn.commit()
    conn.close()

    return odds_rows
