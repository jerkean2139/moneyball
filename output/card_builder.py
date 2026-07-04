"""Build the daily betting card JSON."""
import json, sqlite3
from datetime import datetime
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import DB_PATH, MODE

def build_card(game_date: str, picks: list, bankroll: float, limits: dict, games_reviewed: list = None) -> dict:
    """Build the daily card JSON."""
    straight = [p for p in picks if p["bet_type"] != "parlay"]
    parlays = [p for p in picks if p["bet_type"] == "parlay"]

    total_units = sum(p.get("units", 1) for p in picks)
    total_stake = sum(p["stake"] for p in picks)
    total_potential = sum(p["potential_payout"] for p in picks)

    # Find top play
    top = max(picks, key=lambda p: p.get("confidence", 0)) if picks else None
    headline_parts = [f"{len(picks)} Play{'s' if len(picks) != 1 else ''}"]
    mismatches = [p for p in picks if p.get("tag") == "MISMATCH ALERT"]
    if mismatches:
        headline_parts.append(f"{len(mismatches)} Mismatch Alert{'s' if len(mismatches) != 1 else ''}")
    if parlays:
        headline_parts.append(f"{len(parlays)} Parlay{'s' if len(parlays) != 1 else ''}")

    card = {
        "date": game_date,
        "mode": MODE,
        "generated_at": datetime.now().isoformat(),
        "bankroll": {
            "current": bankroll,
            "unit_value": limits["unit_value"],
            "daily_limit": limits["max_total_stake"],
            "daily_used": round(total_stake, 2),
        },
        "headline": " | ".join(headline_parts),
        "picks": [format_pick(p, i+1) for i, p in enumerate(straight)],
        "parlays": [format_pick(p, i+1) for i, p in enumerate(parlays)],
        "summary": {
            "total_picks": len(picks),
            "total_units": round(total_units, 1),
            "total_stake": f"${total_stake:.2f}",
            "max_potential_payout": f"${total_potential:.2f}",
        },
        "games_reviewed": games_reviewed or [],
    }

    # Store card
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT OR REPLACE INTO daily_cards (card_date, card_json, num_picks, total_units) VALUES (?, ?, ?, ?)",
        (game_date, json.dumps(card), len(picks), total_units),
    )
    conn.commit()
    conn.close()

    return card

def format_pick(pick: dict, rank: int) -> dict:
    """Format a pick for the card JSON."""
    formatted = {
        "rank": rank,
        "game": pick.get("game", ""),
        "time": pick.get("game_time", ""),
        "bet_type": pick["bet_type"].replace("_", " ").title(),
        "side": pick["side"],
        "odds": f"{pick['odds']:+d}" if isinstance(pick['odds'], int) else str(pick['odds']),
        "units": pick.get("units", 1.0),
        "stake": f"${pick['stake']:.2f}",
        "risk": pick.get("risk_rating", 3),
        "risk_label": pick.get("risk_label", "Standard"),
        "confidence": pick.get("confidence", 50),
        "edge": f"{pick.get('edge_pct', 0):.1%}",
        "reasoning": pick.get("reasoning", ""),
    }
    if pick.get("tag"):
        formatted["tag"] = pick["tag"]
    if pick.get("potential_payout"):
        formatted["potential_payout"] = f"${pick['potential_payout']:.2f}"
    if pick.get("top_factors"):
        formatted["key_factors"] = pick["top_factors"]
    if pick.get("parlay_legs"):
        formatted["legs"] = pick["parlay_legs"]
    return formatted
