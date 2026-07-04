import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import MIN_EDGE_PCT

def american_to_implied(odds: int) -> float:
    if odds < 0:
        return abs(odds) / (abs(odds) + 100)
    return 100 / (odds + 100)

def find_edge(model_prob: float, book_odds: int) -> dict:
    """Compare model probability to book odds. Returns edge info."""
    implied = american_to_implied(book_odds)
    edge = model_prob - implied

    return {
        "model_prob": round(model_prob, 4),
        "implied_prob": round(implied, 4),
        "edge_pct": round(edge, 4),
        "is_playable": edge >= MIN_EDGE_PCT,
        "edge_rating": "strong" if edge >= 0.08 else "moderate" if edge >= 0.05 else "marginal" if edge >= 0.03 else "none",
    }

def find_all_edges(prediction: dict, odds_rows: list) -> list:
    """Find edges across all available odds for a game.
    prediction: output from scorer.score_game()
    odds_rows: list of dicts from odds table for this game
    Returns list of playable edges sorted by edge_pct descending.
    """
    edges = []
    for odd in odds_rows:
        market = odd["market"]
        outcome = odd["outcome"]
        price = odd["price"]

        if market == "h2h":
            # Determine if this is home or away
            # We need game context to know — use outcome name
            # The model gives home_win_prob and away_win_prob
            # We'll need the caller to provide team→home/away mapping
            prob = prediction.get("_prob_for_outcome", {}).get(outcome, 0.5)
            edge = find_edge(prob, price)
            if edge["is_playable"]:
                edges.append({
                    **edge,
                    "market": market,
                    "outcome": outcome,
                    "odds": price,
                    "point": odd.get("point"),
                    "book": odd.get("book", "unknown"),
                })

        elif market == "totals":
            book_total = odd.get("point", 8.5)
            predicted = prediction["predicted_total"]
            if outcome == "Over" and predicted > book_total + 0.5:
                total_edge = (predicted - book_total) / 10  # Rough edge estimate
                if total_edge >= MIN_EDGE_PCT:
                    edges.append({
                        "model_prob": round(0.5 + total_edge, 4),
                        "implied_prob": round(american_to_implied(price), 4),
                        "edge_pct": round(total_edge, 4),
                        "is_playable": True,
                        "edge_rating": "strong" if total_edge >= 0.08 else "moderate",
                        "market": "totals",
                        "outcome": f"Over {book_total}",
                        "odds": price,
                        "point": book_total,
                        "book": odd.get("book", "unknown"),
                    })
            elif outcome == "Under" and predicted < book_total - 0.5:
                total_edge = (book_total - predicted) / 10
                if total_edge >= MIN_EDGE_PCT:
                    edges.append({
                        "model_prob": round(0.5 + total_edge, 4),
                        "implied_prob": round(american_to_implied(price), 4),
                        "edge_pct": round(total_edge, 4),
                        "is_playable": True,
                        "edge_rating": "strong" if total_edge >= 0.08 else "moderate",
                        "market": "totals",
                        "outcome": f"Under {book_total}",
                        "odds": price,
                        "point": book_total,
                        "book": odd.get("book", "unknown"),
                    })

    return sorted(edges, key=lambda e: e["edge_pct"], reverse=True)
