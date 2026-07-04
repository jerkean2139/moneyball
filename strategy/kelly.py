import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import KELLY_FRACTION, MAX_SINGLE_BET, UNIT_TIERS, unit_value

def kelly_stake(win_prob: float, odds: int, bankroll: float) -> float:
    """Calculate fractional Kelly stake in dollars."""
    if odds < 0:
        b = 100 / abs(odds)
    else:
        b = odds / 100

    p = win_prob
    q = 1 - p

    if b <= 0:
        return 0.0

    full_kelly = (b * p - q) / b
    if full_kelly <= 0:
        return 0.0

    fractional = full_kelly * KELLY_FRACTION
    stake = bankroll * fractional

    # Caps
    stake = min(stake, MAX_SINGLE_BET)
    stake = max(stake, unit_value(bankroll))

    return round(stake, 2)

def confidence_to_units(confidence: int, edge_pct: float = 0.05) -> float:
    """Map confidence + edge to a 1–5 unit bet size. 1 unit = $5 fixed.

    Base units from confidence tier:
        55–64% → 1u   65–74% → 2u   75–84% → 3u   85–94% → 4u   95%+ → 5u

    +1u bonus when edge clears the high-edge threshold for that tier:
        55–74%: edge ≥ 15%   |   75%+: edge ≥ 20%

    Examples:
        62% conf / 21% edge → 1u + bonus → 2u ($10)
        68% conf / 12% edge → 2u + 0     → 2u ($10)
        83% conf / 22% edge → 3u + bonus → 4u ($20)
        90% conf / 18% edge → 4u + 0     → 4u ($20)
    """
    if confidence >= 95:
        return 5.0
    elif confidence >= 85:
        base, high_edge = 4.0, 0.20
    elif confidence >= 75:
        base, high_edge = 3.0, 0.20
    elif confidence >= 65:
        base, high_edge = 2.0, 0.15
    else:
        base, high_edge = 1.0, 0.15

    bonus = 1.0 if edge_pct >= high_edge else 0.0
    return min(5.0, base + bonus)

def calculate_potential_payout(stake: float, odds: int) -> float:
    """Calculate potential payout including original stake."""
    if odds < 0:
        profit = stake * (100 / abs(odds))
    else:
        profit = stake * (odds / 100)
    return round(stake + profit, 2)
