"""Moneyball AI — Alternate Run Lines (-2.5 and +1.5)

Two alternate run line strategies:
  -2.5 (blowout play): Only when model gives 70%+ AND pitching delta > 1.0.
      ~47% of MLB wins are by 3+ runs, so cover prob = fav_prob * BLOWOUT_COVER_RATE.
      Typical price: +150 to +200.

  +1.5 (safety play): When model gives 45-55% on the dog side.
      Dog only needs to lose by 1 or win outright.
      Cover prob = dog_prob + fav_prob * SAFETY_ONE_RUN_WIN_RATE
      (~35% of wins are by exactly 1 run).
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config import MIN_EDGE_PCT, MIN_CONFIDENCE, MAX_SINGLE_BET, unit_value
from model.edge_finder import find_edge
from strategy.kelly import confidence_to_units, calculate_potential_payout
from strategy.risk import rate_risk, risk_label
from data.odds_client import implied_to_american

# Thresholds for -2.5 blowout plays
BLOWOUT_MIN_PROB = 0.70
BLOWOUT_MIN_PITCHING_DELTA = 1.0
BLOWOUT_COVER_RATE = 0.47  # ~47% of wins are by 3+ runs (MLB historical)

# Thresholds for +1.5 safety plays
SAFETY_DOG_PROB_MIN = 0.45
SAFETY_DOG_PROB_MAX = 0.55
SAFETY_ONE_RUN_WIN_RATE = 0.35  # ~35% of wins are by exactly 1 run


def _find_alt_line_odds(odds_rows: list, team_abbr: str, point: float) -> int | None:
    """Search odds_rows for an alternate run line at the given point spread.

    Args:
        odds_rows: list of odds dicts
        team_abbr: team abbreviation to match in outcome
        point: the spread point (e.g. -2.5 or +1.5)

    Returns:
        American odds int, or None if not found
    """
    # Check both 'spreads' and potential alternate market keys
    spread_keys = {"spreads", "spreads_alt", "alternate_spreads", "run_line"}
    for o in odds_rows:
        if o.get("market") in spread_keys:
            if team_abbr in o.get("outcome", "") and o.get("point") == point:
                return o["price"]
    return None


def _synthetic_blowout_odds(fav_ml: int) -> int:
    """Generate synthetic -2.5 odds from the favorite's moneyline.

    -2.5 is significantly harder to cover than -1.5, so the price is
    always a plus line. Typical range: +150 to +200.
    """
    # Heavier favorite → lower plus line (still hard to cover by 3)
    if fav_ml <= -200:
        return 150  # heavy favorite, still +150 for -2.5
    elif fav_ml <= -150:
        return 170
    else:
        return 195


def _synthetic_safety_odds(dog_ml: int) -> int:
    """Generate synthetic +1.5 odds from the underdog's moneyline.

    +1.5 makes the dog much more likely to cover, so the price is
    typically minus money (you're buying 1.5 runs).
    """
    # Bigger dog → less minus money on +1.5
    if dog_ml >= 200:
        return -200  # big dog, +1.5 is very likely to cover
    elif dog_ml >= 150:
        return -170
    elif dog_ml >= 120:
        return -145
    else:
        return -130


def find_alt_line_picks(features: dict, prediction: dict, odds_rows: list,
                        home_abbr: str, away_abbr: str, game_label: str,
                        game: dict, uv: float) -> list:
    """Find alternate run line picks (-2.5 blowout and +1.5 safety).

    Args:
        features: feature dict from build_feature_vector()
        prediction: output from score_game()
        odds_rows: list of odds dicts for this game
        home_abbr: home team abbreviation
        away_abbr: away team abbreviation
        game_label: e.g. "NYY @ BOS"
        game: game dict with game_id, game_time, etc.
        uv: unit value in dollars

    Returns:
        list of pick dicts with bet_type="run_line_alt"
    """
    picks = []

    home_prob = prediction.get("home_win_prob", 0.5)
    away_prob = prediction.get("away_win_prob", 0.5)
    conf = prediction.get("confidence", 50)
    pitching_delta = features.get("pitching_composite_delta", 0)

    # Determine favorite and dog
    if home_prob >= away_prob:
        fav_abbr, dog_abbr = home_abbr, away_abbr
        fav_prob, dog_prob = home_prob, away_prob
        fav_delta_sign = 1  # positive delta means home pitcher is better
    else:
        fav_abbr, dog_abbr = away_abbr, home_abbr
        fav_prob, dog_prob = away_prob, home_prob
        fav_delta_sign = -1

    # The pitching delta is always home - away; we want the absolute mismatch
    # in the direction of the favorite
    fav_pitching_delta = pitching_delta * fav_delta_sign

    # ─── -2.5 Blowout Play ─────────────────────────────────────────────
    if fav_prob >= BLOWOUT_MIN_PROB and fav_pitching_delta > BLOWOUT_MIN_PITCHING_DELTA:
        cover_prob = fav_prob * BLOWOUT_COVER_RATE

        # Only bet -2.5 when a real book has posted an alternate run line.
        # Synthetic pricing from full-game ML embeds our own assumption about
        # the +120/+170/+195 compression curve, so any "edge" against it is
        # circular. If no real -2.5 line exists, skip this pick.
        blowout_odds = _find_alt_line_odds(odds_rows, fav_abbr, -2.5)
        if blowout_odds is None:
            print(f"  [alt_lines] {game_label} | qualifies for -2.5 but no real alt-line odds available")
            blowout_odds = None

        edge = find_edge(cover_prob, blowout_odds) if blowout_odds is not None else {"is_playable": False, "edge_pct": 0}

        if edge["is_playable"] and conf >= MIN_CONFIDENCE:
            # Blowout plays get slightly reduced confidence
            blowout_conf = max(30, conf - 10)
            units = confidence_to_units(blowout_conf, edge["edge_pct"])
            stake = round(units * uv, 2)
            stake = min(stake, MAX_SINGLE_BET)
            payout = calculate_potential_payout(stake, blowout_odds)

            reasoning = (
                f"BLOWOUT -2.5: Model {fav_prob:.0%} win prob with "
                f"{fav_pitching_delta:.1f}sigma pitching advantage. "
                f"Cover prob {cover_prob:.0%} ({BLOWOUT_COVER_RATE:.0%} of wins by 3+). "
                f"Plus-money value at {'+' if blowout_odds > 0 else ''}{blowout_odds}."
            )

            pick = {
                "game_id": game.get("game_id"),
                "game": game_label,
                "game_time": game.get("game_time", ""),
                "bet_type": "run_line_alt",
                "side": f"{fav_abbr} -2.5",
                "odds": blowout_odds,
                "units": units,
                "stake": stake,
                "potential_payout": payout,
                "confidence": blowout_conf,
                "edge_pct": edge["edge_pct"],
                "reasoning": reasoning,
                "tag": "BLOWOUT PLAY",
            }
            pick["risk_rating"] = rate_risk(pick)
            pick["risk_label"] = risk_label(pick["risk_rating"])
            picks.append(pick)

            print(f"  [alt_lines] {game_label} | {fav_abbr} -2.5 ({blowout_odds}) | "
                  f"cover {cover_prob:.0%} edge {edge['edge_pct']:.1%} | BLOWOUT PLAY")

    # ─── +1.5 Safety Play ──────────────────────────────────────────────
    # The dog side: dog_prob is in the range we want (45-55%)
    if SAFETY_DOG_PROB_MIN <= dog_prob <= SAFETY_DOG_PROB_MAX:
        # +1.5 cover probability:
        # Dog covers if: dog wins outright OR fav wins by exactly 1
        # = dog_prob + fav_prob * 0.35
        safety_cover_prob = dog_prob + fav_prob * SAFETY_ONE_RUN_WIN_RATE

        # Same rule for +1.5: real book or no bet.
        safety_odds = _find_alt_line_odds(odds_rows, dog_abbr, 1.5)
        if safety_odds is None:
            print(f"  [alt_lines] {game_label} | qualifies for +1.5 but no real alt-line odds available")

        edge = find_edge(safety_cover_prob, safety_odds) if safety_odds is not None else {"is_playable": False, "edge_pct": 0}

        if edge["is_playable"] and conf >= MIN_CONFIDENCE:
            safety_conf = max(30, conf - 5)
            units = confidence_to_units(safety_conf, edge["edge_pct"])
            stake = round(units * uv, 2)
            stake = min(stake, MAX_SINGLE_BET)
            payout = calculate_potential_payout(stake, safety_odds)

            reasoning = (
                f"SAFETY +1.5: {dog_abbr} at {dog_prob:.0%} model prob. "
                f"Only needs to win or lose by 1. "
                f"Cover prob {safety_cover_prob:.0%} "
                f"({dog_prob:.0%} win + {fav_prob:.0%} * 35% one-run wins). "
                f"Minus-money value but high cover rate."
            )

            pick = {
                "game_id": game.get("game_id"),
                "game": game_label,
                "game_time": game.get("game_time", ""),
                "bet_type": "run_line_alt",
                "side": f"{dog_abbr} +1.5",
                "odds": safety_odds,
                "units": units,
                "stake": stake,
                "potential_payout": payout,
                "confidence": safety_conf,
                "edge_pct": edge["edge_pct"],
                "reasoning": reasoning,
                "tag": "SAFETY PLAY",
            }
            pick["risk_rating"] = rate_risk(pick)
            pick["risk_label"] = risk_label(pick["risk_rating"])
            picks.append(pick)

            print(f"  [alt_lines] {game_label} | {dog_abbr} +1.5 ({safety_odds}) | "
                  f"cover {safety_cover_prob:.0%} edge {edge['edge_pct']:.1%} | SAFETY PLAY")

    if not picks:
        # Only log if we were close to qualifying
        if fav_prob >= 0.65 or (SAFETY_DOG_PROB_MIN - 0.05 <= dog_prob <= SAFETY_DOG_PROB_MAX + 0.05):
            print(f"  [alt_lines] {game_label} | No alt-line edge "
                  f"(fav {fav_prob:.0%}, dog {dog_prob:.0%}, "
                  f"pitch delta {fav_pitching_delta:.2f})")

    return picks


if __name__ == "__main__":
    # Quick test with synthetic data
    test_features = {
        "pitching_composite_delta": 1.3,
        "offense_composite_delta": 0.4,
        "bullpen_composite_delta": 0.2,
        "park_weather_factor": 0.0,
        "home_advantage": 0.15,
        "situational_factor": 0.0,
    }

    test_prediction = {
        "home_win_prob": 0.72,
        "away_win_prob": 0.28,
        "predicted_total": 8.5,
        "confidence": 78,
    }

    test_odds = [
        {"market": "h2h", "outcome": "HOM", "price": -190, "point": None, "book": "synthetic"},
        {"market": "h2h", "outcome": "AWY", "price": 165, "point": None, "book": "synthetic"},
        {"market": "spreads", "outcome": "HOM", "price": -110, "point": -1.5, "book": "synthetic"},
        {"market": "spreads", "outcome": "AWY", "price": 130, "point": 1.5, "book": "synthetic"},
    ]

    test_game = {"game_id": 99999, "game_time": "19:10"}

    print("[alt_lines] Test -2.5 blowout + +1.5 safety:")
    picks = find_alt_line_picks(
        test_features, test_prediction, test_odds,
        "HOM", "AWY", "AWY @ HOM", test_game, 5.0
    )
    for p in picks:
        tag = f" [{p.get('tag')}]" if p.get("tag") else ""
        print(f"  {p['bet_type']}: {p['side']} ({p['odds']}) | "
              f"{p['units']}u ${p['stake']} | edge {p['edge_pct']:.1%}{tag}")

    # Test safety play (close matchup, dog at ~48%)
    print("\n[alt_lines] Test safety play (close game):")
    test_prediction_close = {
        "home_win_prob": 0.52,
        "away_win_prob": 0.48,
        "predicted_total": 8.0,
        "confidence": 58,
    }
    test_features_close = {
        "pitching_composite_delta": 0.2,
        "offense_composite_delta": 0.1,
    }
    picks2 = find_alt_line_picks(
        test_features_close, test_prediction_close, test_odds,
        "HOM", "AWY", "AWY @ HOM", test_game, 5.0
    )
    for p in picks2:
        tag = f" [{p.get('tag')}]" if p.get("tag") else ""
        print(f"  {p['bet_type']}: {p['side']} ({p['odds']}) | "
              f"{p['units']}u ${p['stake']} | edge {p['edge_pct']:.1%}{tag}")
