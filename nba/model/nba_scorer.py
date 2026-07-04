"""NBA scoring model — predict spread, total, and win probability.

Core logic (professional handicapper approach):
  • Net rating differential adjusted for pace
  • Home court advantage: +3.0 pts
  • Rest factor: +0.75 pts per extra rest day vs opponent
  • Back-to-back penalty: -2.5 pts
  • Recent form (last 10): ±1.5 pts if team won 7+ or 3- of last 10
  • Strength of schedule: ignored (small effect mid-season)

Confidence:
  Derived from how far the predicted spread deviates from 50/50, discounted
  by small sample size early in season.
"""
import math
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from nba.config import (
    HOME_COURT_PTS, SPREAD_TO_WINPROB, MIN_CONFIDENCE, SEASON
)

LEAGUE_AVG_PACE  = 99.5   # typical 2025-26 pace
LEAGUE_AVG_PPG   = 115.0  # per team per game


def _logistic(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def score_nba_game(
    home_stats: dict,
    away_stats: dict,
    home_rest: int = 2,
    away_rest: int = 2,
    is_neutral: bool = False,
    games_played: int = 50,
) -> dict:
    """Score one NBA game. Returns prediction dict.

    Parameters
    ----------
    home_stats / away_stats : dicts with keys ortg, drtg, pace, last10_w, last10_l
    home_rest / away_rest   : days since last game
    is_neutral              : True for neutral court (Finals, All-Star, etc.)
    games_played            : games played this season (for early-season discount)
    """
    home_ortg = home_stats.get("ortg") or LEAGUE_AVG_PPG
    home_drtg = home_stats.get("drtg") or LEAGUE_AVG_PPG
    away_ortg = away_stats.get("ortg") or LEAGUE_AVG_PPG
    away_drtg = away_stats.get("drtg") or LEAGUE_AVG_PPG
    home_pace = home_stats.get("pace") or LEAGUE_AVG_PACE
    away_pace = away_stats.get("pace") or LEAGUE_AVG_PACE
    avg_pace  = (home_pace + away_pace) / 2

    # ── Net rating approach (correct formula) ────────────────────────────────
    # Margin = home net rating - away net rating, scaled to per-game points.
    # net_rtg = ORtg - DRtg (higher = better team)
    # Derivation: expected_pts = team_ORtg + (opp_DRtg - LEAGUE_AVG)
    # margin = home_expected - away_expected = (home_ortg - home_drtg) - (away_ortg - away_drtg)
    home_net_rtg = home_ortg - home_drtg
    away_net_rtg = away_ortg - away_drtg
    pace_factor  = avg_pace / 100.0
    # Convert per-100-possession margin to per-game points
    raw_spread = (home_net_rtg - away_net_rtg) * pace_factor

    # ── Adjustments ──────────────────────────────────────────────────────────
    # Home court
    hca = 0.0 if is_neutral else HOME_COURT_PTS

    # Rest advantage (capped at 3 extra days)
    rest_diff = min(home_rest, 5) - min(away_rest, 5)
    rest_adj  = rest_diff * 0.6  # each extra rest day worth ~0.6 pts

    # Back-to-back (if rest_days == 1)
    b2b_adj = 0.0
    if home_rest == 1:
        b2b_adj -= 2.5
    if away_rest == 1:
        b2b_adj += 2.5

    # Recent form (last 10 games)
    home_l10w = home_stats.get("last10_w", 5)
    away_l10w = away_stats.get("last10_w", 5)
    form_adj = 0.0
    if home_l10w >= 7:
        form_adj += 1.5
    elif home_l10w <= 3:
        form_adj -= 1.5
    if away_l10w >= 7:
        form_adj -= 1.5
    elif away_l10w <= 3:
        form_adj += 1.5

    # Total adjustment
    predicted_spread = raw_spread + hca + rest_adj + b2b_adj + form_adj

    # ── Win probability ───────────────────────────────────────────────────────
    home_win_prob = _logistic(predicted_spread * SPREAD_TO_WINPROB)
    away_win_prob = 1.0 - home_win_prob

    # ── Total prediction ─────────────────────────────────────────────────────
    # Total = avg of both teams' adjusted pace × offense/defense blend
    avg_ortg = (home_ortg + away_ortg) / 2
    avg_drtg = (home_drtg + away_drtg) / 2
    effective_ppg = (avg_ortg + avg_drtg) / 2  # blend offense and defense
    predicted_total = effective_ppg * 2 * pace_factor

    # ── Confidence ────────────────────────────────────────────────────────────
    # NBA spread bets: win prob rarely exceeds 65% even for big favorites.
    # Use net rating differential as the primary confidence driver instead.
    home_net = home_stats.get("net_rtg") or (home_ortg - home_drtg)
    away_net = away_stats.get("net_rtg") or (away_ortg - away_drtg)
    net_diff = home_net - away_net  # positive = home team clearly better

    # Base confidence from net rating gap (5pt gap → ~65%, 10pt → ~80%)
    conf_from_ratings = 50 + abs(net_diff) * 3.0

    # Boost from adjustments (rest, form, b2b) that add certainty
    adj_impact = abs(b2b_adj) + abs(rest_adj) + abs(form_adj)
    conf_from_adj = adj_impact * 4.0

    raw_conf = conf_from_ratings + conf_from_adj

    # Early season discount
    discount = 20 if games_played < 15 else (10 if games_played < 30 else 0)
    confidence = max(30, min(92, int(raw_conf - discount)))

    # ── Top factors ──────────────────────────────────────────────────────────
    factors = []
    net_gap = home_net_rtg - away_net_rtg
    if abs(net_gap) > 3:
        direction = "Home" if net_gap > 0 else "Away"
        factors.append({"label": f"{direction} Net Rating Edge (+{abs(net_gap):.1f} pts/100)", "impact": round(net_gap * pace_factor, 1)})
    if abs(b2b_adj) > 0:
        side = "Home" if home_rest == 1 else "Away"
        factors.append({"label": f"{side} Back-to-Back", "impact": round(b2b_adj, 1)})
    if abs(rest_adj) > 0.5:
        factors.append({"label": "Rest Advantage", "impact": round(rest_adj, 1)})
    if abs(form_adj) > 0:
        factors.append({"label": "Recent Form (L10)", "impact": round(form_adj, 1)})
    if not is_neutral:
        factors.append({"label": "Home Court", "impact": HOME_COURT_PTS})

    return {
        "predicted_spread": round(predicted_spread, 2),
        "predicted_total":  round(predicted_total, 1),
        "home_win_prob":    round(home_win_prob, 4),
        "away_win_prob":    round(away_win_prob, 4),
        "confidence":       confidence,
        "raw_spread":       round(raw_spread, 2),
        "adjustments": {
            "hca":      round(hca, 2),
            "rest":     round(rest_adj, 2),
            "b2b":      round(b2b_adj, 2),
            "form":     round(form_adj, 2),
        },
        "top_factors": sorted(factors, key=lambda f: abs(f["impact"]), reverse=True)[:4],
    }


def find_spread_edge(
    predicted_spread: float,
    book_spread: float,
    book_odds: int = -110,
) -> dict:
    """Find the better side of a spread bet.

    Conventions:
      predicted_spread > 0  → home team wins by X (positive = home favored)
      book_spread < 0       → home team must cover (e.g. -8.5 means home -8.5)

    Logic:
      book_required = abs(book_spread)  → home must win by this much
      diff = predicted_spread - book_required
        diff > 0 → model says home wins by MORE → bet home cover
        diff < 0 → model says home wins by LESS → bet away (take the points)
    """
    book_required = abs(book_spread)
    diff = predicted_spread - book_required  # positive = home covers

    if abs(diff) < 1.0:
        return {"has_edge": False, "side": None, "edge_pct": 0.0}

    sigma = 11.0  # NBA final-margin std dev ≈ 11 pts
    z = abs(diff) / sigma
    cover_prob = 0.5 * (1 + math.erf(z / math.sqrt(2)))
    implied = _ati(book_odds)
    edge = cover_prob - implied

    return {
        "has_edge":    edge >= 0.04,
        "side":        "home" if diff > 0 else "away",
        "spread_diff": round(diff, 2),
        "cover_prob":  round(cover_prob, 4),
        "edge_pct":    round(edge, 4),
    }


def _ati(odds: int) -> float:
    if odds < 0:
        return abs(odds) / (abs(odds) + 100)
    return 100 / (odds + 100)


def find_total_edge(
    predicted_total: float,
    book_total: float,
    over_odds: int = -110,
) -> dict:
    sigma = 14.0  # NBA game total std dev ≈ 14 pts
    diff = predicted_total - book_total

    if abs(diff) < 2.5:
        return {"has_edge": False, "side": None, "edge_pct": 0.0}

    z = abs(diff) / sigma
    cover_prob = 0.5 * (1 + math.erf(z / math.sqrt(2)))
    implied = _ati(over_odds)
    edge = cover_prob - implied
    side = "Over" if diff > 0 else "Under"

    return {
        "has_edge": edge >= 0.04,
        "side":     side,
        "cover_prob": round(cover_prob, 4),
        "edge_pct": round(edge, 4),
    }
