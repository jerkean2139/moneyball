"""NBA odds client — The Odds API for NBA spreads, totals, and moneylines."""
import os, sys, requests
from datetime import datetime

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

ODDS_API_KEY  = os.environ.get("ODDS_API_KEY")
ODDS_API_BASE = "https://api.the-odds-api.com/v4"
NBA_SPORT     = "basketball_nba"

# Re-use the usage tracker from MLB odds_client
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
try:
    from data.odds_client import save_odds_usage
except ImportError:
    def save_odds_usage(headers): pass


def _american_to_implied(odds: int) -> float:
    if odds < 0:
        return abs(odds) / (abs(odds) + 100)
    return 100 / (odds + 100)


def fetch_nba_odds() -> list[dict]:
    """Fetch NBA spreads, totals, and moneylines from The Odds API.

    Returns list of dicts:
      {game_id_api, home_team, away_team, market, outcome, price, point, book}
    """
    if not ODDS_API_KEY:
        print("[nba_odds] No ODDS_API_KEY — skipping")
        return []

    url = f"{ODDS_API_BASE}/sports/{NBA_SPORT}/odds/"
    params = {
        "apiKey":      ODDS_API_KEY,
        "regions":     "us",
        "markets":     "h2h,spreads,totals",
        "oddsFormat":  "american",
        "bookmakers":  "fanduel,draftkings,betmgm",
    }
    try:
        r = requests.get(url, params=params, timeout=15)
        r.raise_for_status()
        save_odds_usage(r.headers)
        events = r.json()
    except requests.RequestException as exc:
        print(f"[nba_odds] API error: {exc}")
        return []

    rows = []
    for event in events:
        eid       = event.get("id", "")
        home_team = event.get("home_team", "")
        away_team = event.get("away_team", "")
        for bm in event.get("bookmakers", []):
            book = bm.get("key", "unknown")
            for mkt in bm.get("markets", []):
                mkey = mkt.get("key", "")
                for oc in mkt.get("outcomes", []):
                    price = oc.get("price")
                    if price is None:
                        continue
                    rows.append({
                        "game_id_api": eid,
                        "home_team":   home_team,
                        "away_team":   away_team,
                        "market":      mkey,
                        "outcome":     oc.get("name", ""),
                        "price":       int(price),
                        "point":       oc.get("point"),
                        "book":        book,
                    })

    print(f"[nba_odds] Fetched {len(rows)} NBA odds rows")
    return rows


def match_odds_to_game(odds_rows: list[dict], game: dict) -> list[dict]:
    """Match Odds API rows to an nba_games entry by team name/abbreviation."""
    from nba.data.nba_client import NBA_TEAM_IDS

    home_id = game.get("home_team_id")
    away_id = game.get("away_team_id")
    home_info = NBA_TEAM_IDS.get(home_id, ("", "", "", "", ""))
    away_info = NBA_TEAM_IDS.get(away_id, ("", "", "", "", ""))
    home_name_parts = home_info[1].lower().split()  # e.g. ["boston", "celtics"]
    away_name_parts = away_info[1].lower().split()

    matched = []
    for row in odds_rows:
        ht = row["home_team"].lower()
        at = row["away_team"].lower()
        # Match if any word from team name appears in Odds API team name
        h_match = any(p in ht for p in home_name_parts)
        a_match = any(p in at for p in away_name_parts)
        if h_match and a_match:
            matched.append(row)

    return matched


def get_book_spread(odds_rows: list[dict], home_abbr: str) -> tuple[float | None, int]:
    """Return (book_spread, odds) for the home team spread. -3.5 means home favored by 3.5."""
    for row in odds_rows:
        if row["market"] == "spreads" and row["point"] is not None:
            if row["point"] < 0:  # negative point = home giving up points = home favorite
                return float(row["point"]), row["price"]
    # Fallback: find spread for home team name
    for row in odds_rows:
        if row["market"] == "spreads" and home_abbr.lower() in row["outcome"].lower():
            return float(row["point"]) if row["point"] is not None else None, row["price"]
    return None, -110


def get_book_total(odds_rows: list[dict]) -> tuple[float | None, int]:
    """Return (book_total, Over_odds)."""
    for row in odds_rows:
        if row["market"] == "totals" and row["outcome"] == "Over" and row["point"]:
            return float(row["point"]), row["price"]
    return None, -110


def get_ml_odds(odds_rows: list[dict], is_home: bool) -> int:
    """Return moneyline odds for home or away team."""
    side_key = "home" if is_home else "away"
    prices = []
    for row in odds_rows:
        if row["market"] == "h2h":
            # Home team listed first alphabetically is tricky — use point=None
            # We identify by price: lower absolute = favorite
            prices.append(row["price"])
    if len(prices) >= 2:
        prices.sort()  # favorite has lower abs value
        return prices[0] if is_home else prices[1]
    return -110 if is_home else +100
