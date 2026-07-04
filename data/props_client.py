"""Player prop odds client — pitcher strikeouts only.

Fetches via The Odds API event-level endpoint (required for player props).
Flow: events list → per-event prop odds → store → find edges via Poisson model.
Min edge raised to 8% for props (higher variance than game lines).
"""

import sys
import os
import math
import sqlite3
import requests
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import DB_PATH, ODDS_API_BASE, ODDS_API_KEY
from data.odds_client import save_odds_usage

# Tiered min edges — strikeouts are the most reliable model, others need more cushion
PROP_MIN_EDGE_K   = 0.08   # Strikeouts: Poisson model is solid, 8% min
PROP_MIN_EDGE_H   = 0.12   # Hits: BABIP-luck driven, 12% min
PROP_MIN_EDGE_TB  = 0.12   # Total bases: same as hits
PROP_MIN_EDGE_HR  = 0.15   # HR: tiny sample, most variance, 15% min

PROP_MIN_EDGE = PROP_MIN_EDGE_K  # default for backwards compat


# ── helpers ──────────────────────────────────────────────────────────────────

def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _american_to_implied(odds: int) -> float:
    if odds < 0:
        return abs(odds) / (abs(odds) + 100)
    return 100 / (odds + 100)


def _poisson_over_prob(lam: float, line: float) -> float:
    """P(Poisson(lam) > line) — i.e. P(X >= ceil(line)) for half-point lines."""
    threshold = int(math.floor(line))
    cumulative = 0.0
    for k in range(threshold + 1):
        cumulative += (lam ** k) * math.exp(-lam) / math.factorial(k)
    return max(0.0, min(1.0, 1.0 - cumulative))


# ── Create table ─────────────────────────────────────────────────────────────

_init_conn = sqlite3.connect(DB_PATH)
_init_conn.execute("""
    CREATE TABLE IF NOT EXISTS prop_odds (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        game_id INTEGER,
        player_name TEXT NOT NULL,
        market TEXT NOT NULL,
        outcome TEXT NOT NULL,
        line REAL,
        price INTEGER NOT NULL,
        book TEXT NOT NULL,
        pulled_at TEXT NOT NULL
    )
""")
_init_conn.commit()
_init_conn.close()


# ── public API ───────────────────────────────────────────────────────────────

def fetch_prop_odds() -> list[dict]:
    """Fetch pitcher strikeout prop odds from The Odds API (event-level endpoint).

    Player props require the per-event endpoint:
      GET /v4/sports/baseball_mlb/events/{eventId}/odds
    We first list today's events, then iterate per event.

    Returns stored row dicts (one per player/side/book).
    """
    print("[props_client] Fetching pitcher strikeout prop odds...")

    if not ODDS_API_KEY:
        print("[props_client] No ODDS_API_KEY configured — skipping props fetch")
        return []

    # Step 1: get today's event IDs
    events_url = f"{ODDS_API_BASE}/sports/baseball_mlb/events"
    try:
        r = requests.get(events_url, params={"apiKey": ODDS_API_KEY}, timeout=15)
        r.raise_for_status()
        events = r.json()
    except requests.RequestException as exc:
        print(f"[props_client] Events list failed: {exc}")
        return []

    if not isinstance(events, list):
        print(f"[props_client] Unexpected events response: {type(events)}")
        return []

    conn = _conn()
    stored: list[dict] = []
    now = datetime.now().isoformat()

    for event in events:
        event_id = event.get("id")
        home_team = event.get("home_team", "")
        away_team = event.get("away_team", "")

        if not event_id:
            continue

        # Resolve internal game_id by matching team names
        row = conn.execute(
            """
            SELECT g.game_id
            FROM games g
            JOIN teams ht ON ht.team_id = g.home_team_id
            JOIN teams at ON at.team_id = g.away_team_id
            WHERE (ht.name = ? OR ht.abbreviation = ?)
              AND (at.name = ? OR at.abbreviation = ?)
            ORDER BY g.game_date DESC
            LIMIT 1
            """,
            (home_team, home_team, away_team, away_team),
        ).fetchone()
        game_id = row["game_id"] if row else None

        # Step 2: fetch prop odds for this event
        odds_url = f"{ODDS_API_BASE}/sports/baseball_mlb/events/{event_id}/odds"
        try:
            r = requests.get(
                odds_url,
                params={
                    "apiKey":      ODDS_API_KEY,
                    "regions":     "us",
                    "markets":     "pitcher_strikeouts,batter_hits,batter_total_bases,batter_home_runs",
                    "oddsFormat":  "american",
                    "bookmakers":  "fanduel,draftkings,betmgm",
                },
                timeout=15,
            )
            r.raise_for_status()
            event_data = r.json()
            save_odds_usage(r.headers)
        except requests.RequestException as exc:
            print(f"[props_client] Event {event_id} odds failed: {exc}")
            continue

        for bookmaker in event_data.get("bookmakers", []):
            book = bookmaker.get("key", "unknown")
            for market in bookmaker.get("markets", []):
                market_key = market.get("key", "")
                if market_key not in ("pitcher_strikeouts", "batter_hits",
                                      "batter_total_bases", "batter_home_runs"):
                    continue
                for outcome in market.get("outcomes", []):
                    price = outcome.get("price")
                    if price is None:
                        continue
                    player_name = outcome.get("description", outcome.get("name", ""))
                    side = outcome.get("name", "")   # "Over" / "Under"
                    point = outcome.get("point")

                    conn.execute(
                        """
                        INSERT INTO prop_odds
                            (game_id, player_name, market, outcome, line, price, book, pulled_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (game_id, player_name, market_key, side, point, int(price), book, now),
                    )
                    stored.append({
                        "game_id": game_id,
                        "player_name": player_name,
                        "market": market_key,
                        "outcome": side,
                        "line": point,
                        "price": int(price),
                        "book": book,
                    })

    conn.commit()
    conn.close()
    print(f"[props_client] Fetched and stored {len(stored)} strikeout prop rows")
    return stored


def find_prop_edges(
    game_id: int,
    pitcher_stats: dict,
    team_batting: dict = None,
    pitcher_name: str = None,
) -> list[dict]:
    """Find strikeout prop edges using a Poisson model against the book line.

    Parameters
    ----------
    game_id : int
    pitcher_stats : dict
        Needs 'k_per_9' and optionally 'innings_pitched', 'games_started'.
    pitcher_name : str, optional
        If provided, only evaluate props for this specific pitcher. This is
        critical — without it, the function would apply one pitcher's K/9
        to all pitchers' prop lines in the same game.

    Returns
    -------
    list[dict]  sorted by edge_pct descending, only edges >= PROP_MIN_EDGE.
    """
    name_display = pitcher_name or "unknown"
    print(f"[props_client] Finding strikeout edges for {name_display} in game {game_id}...")

    conn = _conn()

    # Filter to this specific pitcher's prop lines if name is provided
    if pitcher_name:
        # Match on last name at minimum — books may have different name formats
        last = pitcher_name.strip().split()[-1].lower()
        rows = conn.execute(
            """
            SELECT player_name, outcome, line, MAX(price) as price, book
            FROM prop_odds
            WHERE game_id = ? AND market = 'pitcher_strikeouts'
              AND line IS NOT NULL
              AND LOWER(player_name) LIKE ?
            GROUP BY player_name, outcome, line
            ORDER BY outcome
            """,
            (game_id, f"%{last}%"),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT player_name, outcome, line, MAX(price) as price, book
            FROM prop_odds
            WHERE game_id = ? AND market = 'pitcher_strikeouts'
              AND line IS NOT NULL
            GROUP BY player_name, outcome, line
            ORDER BY player_name, outcome
            """,
            (game_id,),
        ).fetchall()
    conn.close()

    if not rows:
        print(f"[props_client] No strikeout props found for game {game_id}")
        return []

    # Build expected Ks: prefer last-3-starts rate if available
    k_per_9 = pitcher_stats.get("k_per_9_l3") or pitcher_stats.get("k_per_9")
    ip = pitcher_stats.get("innings_pitched")
    gs = pitcher_stats.get("games_started")

    if k_per_9 is None or k_per_9 <= 0:
        print(f"[props_client] No K/9 data for {name_display} — skipping")
        return []

    # Sanity cap: no SP has ever averaged 13+ K/9 over a full season
    # Outlier data (tiny sample) can produce absurd K/9 values
    k_per_9 = min(float(k_per_9), 13.0)

    if ip is not None and gs is not None and gs > 0:
        expected_innings = ip / gs
    else:
        expected_innings = 5.5

    # Cap expected innings: starters average 4.5–6.5 IP in 2024 era
    expected_innings = max(3.0, min(expected_innings, 6.5))
    expected_ks = k_per_9 * expected_innings / 9.0

    edges: list[dict] = []
    for row in rows:
        line = float(row["line"])
        price = int(row["price"])
        side = row["outcome"]
        implied = _american_to_implied(price)

        over_prob = _poisson_over_prob(expected_ks, line)
        model_prob = over_prob if side == "Over" else (1.0 - over_prob)
        edge_pct = model_prob - implied

        if edge_pct >= PROP_MIN_EDGE:
            confidence = min(92, max(58, int(58 + edge_pct * 340)))
            edges.append({
                "player_name":  row["player_name"],
                "prop_type":    "pitcher_strikeouts",
                "side":         side,
                "line":         line,
                "odds":         price,
                "edge_pct":     round(edge_pct, 4),
                "confidence":   confidence,
                "book":         row["book"],
                "expected_ks":  round(expected_ks, 2),
                "reasoning":    (
                    f"Model projects {expected_ks:.1f} Ks "
                    f"({k_per_9:.1f} K/9 × {expected_innings:.1f} IP). "
                    f"Book line {line} {side} implies {implied:.1%}; "
                    f"model says {model_prob:.1%}."
                ),
            })
            print(
                f"[props_client]   EDGE: {row['player_name']} K {side} {line} "
                f"@ {price} | exp Ks={expected_ks:.1f}, edge={edge_pct:.1%}"
            )

    edges.sort(key=lambda e: e["edge_pct"], reverse=True)
    print(f"[props_client] {len(edges)} strikeout edges for game {game_id}")
    return edges


def find_batter_edges(
    game_id: int,
    batting_team_stats: dict,
    opposing_pitcher_stats: dict,
) -> list[dict]:
    """Find hits, total bases, and HR prop edges using a team-level model.

    NOTE: This is a tier-2 model — it has no individual player stats, only
    team OPS and opposing pitcher ERA. Edges require 12-15% to qualify.
    The model works best as a contrarian signal (fading overpriced props on
    bad offenses vs elite pitchers, or backing Under on poor lineups).

    Returns list[dict] sorted by edge_pct descending.
    """
    LEAGUE_AVG_OPS  = 0.720
    LEAGUE_AVG_ERA  = 4.20
    LEAGUE_HITS_PG  = 8.5   # team hits per game league average
    LEAGUE_HR_PG    = 1.1   # team HRs per game league average

    team_ops = batting_team_stats.get("ops") or LEAGUE_AVG_OPS
    pitcher_era = opposing_pitcher_stats.get("era") or LEAGUE_AVG_ERA

    # Adjustment: relative offensive quality vs pitcher quality
    off_adj  = team_ops / LEAGUE_AVG_OPS
    pit_adj  = LEAGUE_AVG_ERA / max(pitcher_era, 2.0)  # lower ERA = tougher pitcher
    factor   = off_adj * pit_adj

    # Expected output per game (team level → per batter)
    exp_team_hits = LEAGUE_HITS_PG * factor
    exp_per_batter_hits = exp_team_hits / 9.0
    exp_per_batter_tb   = exp_per_batter_hits * 1.45  # TB ~ hits * 1.45 rough ratio
    exp_per_batter_hr   = (LEAGUE_HR_PG * factor) / 9.0

    conn = _conn()
    rows = conn.execute(
        """
        SELECT player_name, market, outcome, line, MAX(price) as price, book
        FROM prop_odds
        WHERE game_id = ?
          AND market IN ('batter_hits', 'batter_total_bases', 'batter_home_runs')
          AND line IS NOT NULL
        GROUP BY player_name, market, outcome, line
        """,
        (game_id,),
    ).fetchall()
    conn.close()

    if not rows:
        return []

    edges: list[dict] = []
    for row in rows:
        market = row["market"]
        line   = float(row["line"])
        price  = int(row["price"])
        side   = row["outcome"]
        name   = row["player_name"]
        implied = _american_to_implied(price)

        if market == "batter_hits":
            lam = exp_per_batter_hits
            min_edge = PROP_MIN_EDGE_H
            tier = 2
            label = "Hits"
        elif market == "batter_total_bases":
            lam = exp_per_batter_tb
            min_edge = PROP_MIN_EDGE_TB
            tier = 2
            label = "Total Bases"
        else:  # batter_home_runs
            lam = exp_per_batter_hr
            min_edge = PROP_MIN_EDGE_HR
            tier = 3
            label = "Home Run"

        over_prob  = _poisson_over_prob(lam, line)
        model_prob = over_prob if side == "Over" else (1.0 - over_prob)
        edge_pct   = model_prob - implied

        if edge_pct >= min_edge:
            confidence = min(78, max(55, int(55 + edge_pct * 230)))
            edges.append({
                "player_name": name,
                "prop_type":   market,
                "label":       label,
                "tier":        tier,
                "side":        side,
                "line":        line,
                "odds":        price,
                "edge_pct":    round(edge_pct, 4),
                "confidence":  confidence,
                "book":        row["book"],
                "expected_val": round(lam, 2),
                "reasoning": (
                    f"Team-level model: {factor:.2f}x adj (OPS {team_ops:.3f}, "
                    f"opp ERA {pitcher_era:.2f}). "
                    f"Exp {label.lower()} {lam:.2f} vs line {line} {side}."
                ),
            })

    edges.sort(key=lambda e: e["edge_pct"], reverse=True)
    print(f"[props_client] {len(edges)} batter prop edges for game {game_id}")
    return edges
