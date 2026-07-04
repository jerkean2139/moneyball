import math
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import WEIGHTS, SIGMOID_SCALE, EARLY_SEASON_THRESHOLD, EARLY_SEASON_DISCOUNT, MISSING_ADVANCED_DISCOUNT, UNCONFIRMED_LINEUP_DISCOUNT
from model.calibration import apply_calibration

def score_game(features: dict) -> dict:
    """Score a game based on feature vector.
    Returns: {home_win_prob, away_win_prob, predicted_total, confidence, top_factors}
    """
    raw_score = (
        WEIGHTS["pitching"] * features["pitching_composite_delta"] +
        WEIGHTS["offense"] * features["offense_composite_delta"] +
        WEIGHTS["bullpen"] * features["bullpen_composite_delta"] +
        WEIGHTS["park_weather"] * features["park_weather_factor"] +
        WEIGHTS["home"] * features["home_advantage"] +
        WEIGHTS["situational"] * features["situational_factor"]
    )

    # Sigmoid → raw probability, then closed-loop calibration via cached
    # temperature scaling (no-op until 20+ ML picks have settled).
    raw_home_prob = 1 / (1 + math.exp(-SIGMOID_SCALE * raw_score))
    home_win_prob = apply_calibration(raw_home_prob)
    away_win_prob = 1 - home_win_prob

    # Confidence: distance from 50/50
    raw_confidence = abs(home_win_prob - 0.5) * 200

    # Apply discounts
    discount = 0
    if features.get("games_played", 162) < EARLY_SEASON_THRESHOLD:
        discount += EARLY_SEASON_DISCOUNT
    if features.get("missing_advanced_stats"):
        discount += MISSING_ADVANCED_DISCOUNT
    if not features.get("lineups_confirmed"):
        discount += UNCONFIRMED_LINEUP_DISCOUNT

    confidence = max(30, min(100, int(raw_confidence - discount)))

    # Predict total runs
    avg_rpg = (features["home_rpg"] + features["away_rpg"]) / 2
    total_adj = (
        features.get("park_factor_runs_adj", 0) +
        features.get("wind_factor", 0) +
        features.get("temp_factor", 0) +
        features.get("pitcher_suppression_factor", 0) +
        features.get("umpire_adj", 0) * 0.5  # umpire run environment adjustment
    )
    predicted_total = round(avg_rpg * 2 + total_adj, 1)

    # Top contributing factors for reasoning
    factors = []
    pd = features["pitching_composite_delta"]
    od = features["offense_composite_delta"]
    bd = features["bullpen_composite_delta"]

    if abs(pd) > 0.5:
        direction = "Home" if pd > 0 else "Away"
        factors.append({"label": f"{direction} Pitching Edge", "impact": round(pd * 10, 1)})
    if abs(od) > 0.3:
        direction = "Home" if od > 0 else "Away"
        factors.append({"label": f"{direction} Offense Edge", "impact": round(od * 10, 1)})
    if abs(bd) > 0.3:
        direction = "Home" if bd > 0 else "Away"
        factors.append({"label": f"{direction} Bullpen Edge", "impact": round(bd * 10, 1)})
    if abs(features.get("wind_factor", 0)) > 0:
        factors.append({"label": "Wind Factor", "impact": round(features["wind_factor"] * 10, 1)})
    # Labels say "last 7" because momentum is computed from the team's last 7 games
    # overall (home + away combined), not home- or away-specific. Prior labels of
    # "Home Team Hot Streak" implied a home-specific trend that doesn't exist.
    if features.get("home_streak_momentum") == "hot":
        factors.append({"label": "Home team hot (last 7 overall)", "impact": 3.0})
    elif features.get("away_streak_momentum") == "hot":
        factors.append({"label": "Away team hot (last 7 overall)", "impact": 3.0})
    if features.get("home_streak_momentum") == "cold":
        factors.append({"label": "Home team cold (last 7 overall)", "impact": -3.0})
    elif features.get("away_streak_momentum") == "cold":
        factors.append({"label": "Away team cold (last 7 overall)", "impact": -3.0})
    if features.get("umpire_adj", 0) > 0.03:
        factors.append({"label": "Hitter-Friendly Umpire", "impact": round(features["umpire_adj"] * 10, 1)})
    elif features.get("umpire_adj", 0) < -0.03:
        factors.append({"label": "Pitcher-Friendly Umpire", "impact": round(features["umpire_adj"] * 10, 1)})

    framing_delta = features.get("framing_delta", 0)
    if abs(framing_delta) > 0.05:
        direction = "Home" if framing_delta > 0 else "Away"
        factors.append({"label": f"{direction} Catcher Framing Edge", "impact": round(framing_delta * 5, 1)})

    return {
        "home_win_prob": round(home_win_prob, 4),
        "away_win_prob": round(away_win_prob, 4),
        "predicted_total": predicted_total,
        "confidence": confidence,
        "raw_score": round(raw_score, 4),
        "top_factors": sorted(factors, key=lambda f: abs(f["impact"]), reverse=True)[:4],
    }
