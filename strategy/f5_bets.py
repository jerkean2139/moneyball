"""Moneyball AI — First 5 Innings (F5) Bets

F5 bets isolate the starting pitcher matchup by removing bullpen variance.
The F5 model uses only pitching (60%) + offense (30%) + home advantage (10%).
Best when there is a large pitching mismatch (delta > 0.6).
"""

import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config import WEIGHTS, SIGMOID_SCALE, MIN_EDGE_PCT, MIN_CONFIDENCE, MAX_SINGLE_BET, unit_value
from model.edge_finder import find_edge, american_to_implied
from strategy.kelly import confidence_to_units, calculate_potential_payout
from strategy.risk import rate_risk, risk_label
from data.odds_client import implied_to_american

# Standard deviation of total runs over the first 5 innings, MLB-wide.
# Derived from Poisson sum: sqrt(home_rpg*5/9 + away_rpg*5/9) ≈ sqrt(2.4+2.4) ≈ 2.2.
# Used in the cover-probability calculation for F5 totals.
F5_TOTAL_SIGMA = 2.2

# F5-specific weights — no bullpen, no situational, heavier on pitching
F5_WEIGHTS = {
    "pitching": 0.60,
    "offense": 0.30,
    "home": 0.10,
}

# Minimum pitching composite delta to consider F5 picks
MIN_PITCHING_DELTA = 0.6


def calculate_f5_prediction(features: dict) -> dict:
    """Calculate First 5 Innings prediction from the full feature vector.

    Uses only pitching (60%), offense (30%), and home advantage (10%).
    No bullpen, no situational — that is the whole point of F5 bets.

    Returns:
        dict with home_f5_prob, away_f5_prob, f5_predicted_total, f5_confidence
    """
    try:
        raw_score = (
            F5_WEIGHTS["pitching"] * features.get("pitching_composite_delta", 0) +
            F5_WEIGHTS["offense"] * features.get("offense_composite_delta", 0) +
            F5_WEIGHTS["home"] * features.get("home_advantage", 0.15)
        )

        # Same sigmoid transformation as the full-game model
        home_f5_prob = 1 / (1 + math.exp(-SIGMOID_SCALE * raw_score))
        away_f5_prob = 1 - home_f5_prob

        # F5 predicted total: 5/9 of full-game total (first 5 of 9 innings)
        full_game_total = (features.get("home_rpg", 4.3) + features.get("away_rpg", 4.3))
        park_weather_adj = (
            features.get("park_factor_runs_adj", 0) +
            features.get("wind_factor", 0) +
            features.get("temp_factor", 0) +
            features.get("pitcher_suppression_factor", 0)
        )
        full_predicted_total = full_game_total + park_weather_adj
        f5_predicted_total = round(full_predicted_total * 5 / 9, 1)

        # Confidence: distance from 50/50, but subtract 5 because F5 has less
        # data per game (only 5 innings instead of 9)
        raw_confidence = abs(home_f5_prob - 0.5) * 200
        f5_confidence = max(30, min(100, int(raw_confidence - 5)))

        return {
            "home_f5_prob": round(home_f5_prob, 4),
            "away_f5_prob": round(away_f5_prob, 4),
            "f5_predicted_total": f5_predicted_total,
            "f5_confidence": f5_confidence,
        }

    except Exception as exc:
        print(f"  [f5_bets] Error calculating F5 prediction: {exc}")
        return {
            "home_f5_prob": 0.5,
            "away_f5_prob": 0.5,
            "f5_predicted_total": 4.8,
            "f5_confidence": 30,
        }


def _get_f5_odds(odds_rows: list, team_abbr: str) -> int | None:
    """Look for actual F5 moneyline odds in the odds rows.

    Market key might be 'h2h_1st_5_innings' or 'h2h_first_5'.
    Returns American odds int or None if not found.
    """
    f5_market_keys = {"h2h_1st_5_innings", "h2h_first_5", "h2h_q1", "first_half"}
    for o in odds_rows:
        if o.get("market") in f5_market_keys and team_abbr in o.get("outcome", ""):
            return o["price"]
    return None


def _synthetic_f5_ml(full_game_ml: int) -> int:
    """Generate synthetic F5 moneyline from full-game ML.

    F5 lines are less extreme because fewer innings reduce the gap.
    Approximation: F5 ML is roughly full-game ML * 0.7 (compressed toward pick-em).
    """
    if full_game_ml < 0:
        # Favorite: e.g. -180 → -126
        synthetic = int(full_game_ml * 0.7)
        return min(synthetic, -105)  # at least -105
    else:
        # Underdog: e.g. +160 → +112
        synthetic = int(full_game_ml * 0.7)
        return max(synthetic, 105)  # at least +105


def _get_f5_total_odds(odds_rows: list) -> tuple:
    """Look for actual F5 total odds. Returns (point, over_price, under_price) or None."""
    f5_total_keys = {"totals_1st_5_innings", "totals_first_5", "first_5_totals"}
    over_price = None
    under_price = None
    point = None
    for o in odds_rows:
        if o.get("market") in f5_total_keys and o.get("point"):
            point = o["point"]
            if o.get("outcome") == "Over":
                over_price = o["price"]
            elif o.get("outcome") == "Under":
                under_price = o["price"]
    if point and over_price and under_price:
        return (point, over_price, under_price)
    return None


def find_f5_picks(features: dict, odds_rows: list, game_label: str,
                  game: dict, uv: float) -> list:
    """Find First 5 Innings picks when there is a significant pitching mismatch.

    Only produces F5 picks when pitching_composite_delta > 0.6 — this is where
    F5 bets shine because they isolate the starter matchup.

    Args:
        features: feature dict from build_feature_vector()
        odds_rows: list of odds dicts for this game
        game_label: e.g. "NYY @ BOS"
        game: game dict with game_id, game_time, etc.
        uv: unit value in dollars

    Returns:
        list of F5 pick dicts (same format as regular picks)
    """
    picks = []
    pitching_delta = abs(features.get("pitching_composite_delta", 0))

    if pitching_delta < MIN_PITCHING_DELTA:
        return []

    f5 = calculate_f5_prediction(features)

    if f5["f5_confidence"] < MIN_CONFIDENCE:
        return []

    # Determine F5 favorite
    if f5["home_f5_prob"] >= 0.5:
        fav_side = "home"
        fav_prob = f5["home_f5_prob"]
    else:
        fav_side = "away"
        fav_prob = f5["away_f5_prob"]

    # Extract team abbreviations from game_label (format: "AWAY @ HOME")
    parts = game_label.split(" @ ")
    if len(parts) == 2:
        away_abbr, home_abbr = parts[0].strip(), parts[1].strip()
    else:
        away_abbr, home_abbr = "AWAY", "HOME"

    fav_abbr = home_abbr if fav_side == "home" else away_abbr

    # --- F5 Moneyline Pick ---
    # Only fire when a real book has posted F5 ML odds. Synthetic F5 pricing
    # (compressed from full-game ML) inherits the full-game line's bias and
    # adds our own 0.7 compression assumption — betting against that is
    # betting against ourselves. If no real F5 ML market exists, skip ONLY
    # the F5 ML pick — but still try the F5 total below, which has its own
    # independent gate on real F5-totals odds.
    f5_ml_odds = _get_f5_odds(odds_rows, fav_abbr)
    if f5_ml_odds is not None:
        edge = find_edge(fav_prob, f5_ml_odds)

        if edge["is_playable"] and f5_ml_odds > -200:
            units = confidence_to_units(f5["f5_confidence"], edge["edge_pct"])
            stake = round(units * uv, 2)
            stake = min(stake, MAX_SINGLE_BET)
            payout = calculate_potential_payout(stake, f5_ml_odds)

            home_p_comp = features.get("home_pitcher_composite", 0)
            away_p_comp = features.get("away_pitcher_composite", 0)
            delta_display = features.get("pitching_composite_delta", 0)

            reasoning = (
                f"F5 PITCHING MISMATCH: {abs(delta_display):.1f}sigma advantage. "
                f"Pitcher composites: home={home_p_comp:.2f} vs away={away_p_comp:.2f}. "
                f"F5 isolates starter — no bullpen variance."
            )

            pick = {
                "game_id": game.get("game_id"),
                "game": game_label,
                "game_time": game.get("game_time", ""),
                "bet_type": "f5_ml",
                "side": f"{fav_abbr} F5 ML",
                "odds": f5_ml_odds,
                "units": units,
                "stake": stake,
                "potential_payout": payout,
                "confidence": f5["f5_confidence"],
                "edge_pct": edge["edge_pct"],
                "reasoning": reasoning,
                "tag": "FIRST 5",
            }
            pick["risk_rating"] = rate_risk(pick)
            pick["risk_label"] = risk_label(pick["risk_rating"])
            picks.append(pick)

            print(f"  [f5_bets] {game_label} | {fav_abbr} F5 ML {f5_ml_odds} | "
                  f"edge {edge['edge_pct']:.1%} | conf {f5['f5_confidence']}")

    # --- F5 Total Pick ---
    # Same rule: only fire if a real book has posted an F5 total. Synthesizing
    # the line from the model's own predicted total guarantees a "diff" of 0
    # at best and biased nonsense at worst.
    f5_total_data = _get_f5_total_odds(odds_rows)
    if not f5_total_data:
        return picks

    book_f5_total, over_price, under_price = f5_total_data
    predicted_f5_total = f5["f5_predicted_total"]
    total_diff = predicted_f5_total - book_f5_total

    if abs(total_diff) >= 0.5:
        if total_diff > 0:
            side = "Over"
            total_odds = over_price
        else:
            side = "Under"
            total_odds = under_price

        # Cover probability via normal approximation to the Skellam distribution
        # of (home_runs - away_runs) over 5 innings. Replaces the ad-hoc
        # `total_diff / 12` heuristic that produced inflated edges.
        z = abs(total_diff) / F5_TOTAL_SIGMA
        cover_prob = 0.5 * (1 + math.erf(z / math.sqrt(2)))
        total_edge = cover_prob - american_to_implied(total_odds)
        if total_edge >= MIN_EDGE_PCT:
            t_units = 1.0  # conservative on F5 totals
            t_stake = round(t_units * uv, 2)
            t_stake = min(t_stake, MAX_SINGLE_BET)
            t_payout = calculate_potential_payout(t_stake, total_odds)

            t_reasoning = (
                f"F5 TOTAL: Model predicts {predicted_f5_total:.1f} F5 runs "
                f"vs book {book_f5_total}. {'+' if total_diff > 0 else ''}{total_diff:.1f} "
                f"run difference. Starter-driven total."
            )

            t_pick = {
                "game_id": game.get("game_id"),
                "game": game_label,
                "game_time": game.get("game_time", ""),
                "bet_type": "f5_total",
                "side": f"F5 {side} {book_f5_total}",
                "odds": total_odds,
                "units": t_units,
                "stake": t_stake,
                "potential_payout": t_payout,
                "confidence": min(f5["f5_confidence"], 60),
                "edge_pct": round(total_edge, 4),
                "reasoning": t_reasoning,
                "tag": "FIRST 5",
            }
            t_pick["risk_rating"] = rate_risk(t_pick)
            t_pick["risk_label"] = risk_label(t_pick["risk_rating"])
            picks.append(t_pick)

            print(f"  [f5_bets] {game_label} | F5 {side} {book_f5_total} ({total_odds}) | "
                  f"edge {total_edge:.1%}")

    if not picks:
        print(f"  [f5_bets] {game_label} | Pitching delta {pitching_delta:.2f} qualifies "
              f"but no F5 edge found")

    return picks


if __name__ == "__main__":
    # Quick test with synthetic features
    test_features = {
        "pitching_composite_delta": 1.2,
        "offense_composite_delta": 0.3,
        "bullpen_composite_delta": 0.1,
        "park_weather_factor": 0.0,
        "home_advantage": 0.15,
        "situational_factor": 0.0,
        "home_rpg": 4.5,
        "away_rpg": 4.0,
        "park_factor_runs_adj": 0.0,
        "wind_factor": 0.0,
        "temp_factor": 0.0,
        "pitcher_suppression_factor": -0.3,
        "home_pitcher_composite": 1.5,
        "away_pitcher_composite": -0.3,
    }

    print("[f5_bets] Test F5 prediction:")
    pred = calculate_f5_prediction(test_features)
    for k, v in pred.items():
        print(f"  {k}: {v}")

    print("\n[f5_bets] Test F5 pick finding:")
    test_odds = [
        {"market": "h2h", "outcome": "HOM", "price": -170, "point": None, "book": "synthetic"},
        {"market": "h2h", "outcome": "AWY", "price": 150, "point": None, "book": "synthetic"},
    ]
    test_game = {"game_id": 99999, "game_time": "19:10"}
    picks = find_f5_picks(test_features, test_odds, "AWY @ HOM", test_game, 5.0)
    for p in picks:
        print(f"  {p['bet_type']}: {p['side']} ({p['odds']}) | {p['units']}u ${p['stake']} | "
              f"edge {p['edge_pct']:.1%} conf {p['confidence']}")
