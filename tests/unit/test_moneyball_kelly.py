"""
Unit tests for moneyball/strategy/kelly.py.

Pure betting math — but a sign error or odds-conversion bug here drains the
bankroll silently. Test every branch of kelly_stake and the
confidence-to-units mapping.
"""

import pytest

from strategy.kelly import (
    calculate_potential_payout,
    confidence_to_units,
    kelly_stake,
)


class TestKellyStake:
    def test_negative_edge_returns_zero(self):
        # 50% prob at -150 odds: implied break-even 60% — negative edge
        assert kelly_stake(0.5, -150, 1000) == 0.0

    def test_zero_prob_returns_zero(self):
        assert kelly_stake(0.0, +200, 1000) == 0.0

    def test_positive_edge_returns_stake(self):
        # 60% to win at +200 (33% implied) — strong positive edge
        stake = kelly_stake(0.60, +200, 1000)
        assert stake > 0
        assert stake <= 25.0  # capped at MAX_SINGLE_BET

    def test_stake_capped_at_max_single_bet(self):
        # Huge edge → would otherwise be a huge stake
        stake = kelly_stake(0.99, +500, 100_000)
        assert stake == 25.0  # MAX_SINGLE_BET

    def test_stake_floored_at_unit_value(self):
        # Very thin edge → tiny fractional Kelly → floor lifts it to 1 unit ($5)
        stake = kelly_stake(0.5101, +100, 100)
        assert stake == 5.0

    def test_negative_odds_handled(self):
        # 70% to win on a -150 favorite: implied 60%, edge ≈ 10%
        stake = kelly_stake(0.70, -150, 1000)
        assert stake > 0

    def test_zero_b_returns_zero(self):
        # Odds of 0 means b = 0, divide-by-zero short-circuit
        assert kelly_stake(0.6, 0, 1000) == 0.0


class TestConfidenceToUnits:
    @pytest.mark.parametrize("conf,edge,expected", [
        # Tier-only (edge below high-edge threshold)
        (55, 0.05, 1.0),  # 1u tier, no bonus
        (65, 0.05, 2.0),  # 2u tier
        (75, 0.05, 3.0),  # 3u tier
        (85, 0.05, 4.0),  # 4u tier
        (95, 0.05, 5.0),  # 5u — capped, no bonus possible
        # With bonus
        (62, 0.21, 2.0),  # 1u + bonus (edge ≥ 15%)
        (68, 0.16, 3.0),  # 2u + bonus
        (83, 0.22, 4.0),  # 3u + bonus (edge ≥ 20%)
        (90, 0.21, 5.0),  # 4u + bonus
        # Bonus thresholds
        (62, 0.149, 1.0),  # just below 15% threshold
        (62, 0.150, 2.0),  # at threshold gets bonus
        (78, 0.199, 3.0),  # just below 20% threshold for 75-84 tier
        (78, 0.200, 4.0),  # at threshold gets bonus
    ])
    def test_units_table(self, conf, edge, expected):
        assert confidence_to_units(conf, edge) == expected

    def test_max_5_units(self):
        # Cannot exceed 5 even with massive edge
        assert confidence_to_units(95, 0.99) == 5.0


class TestPayout:
    def test_positive_odds_payout(self):
        # $10 at +200: profit $20 → total $30
        assert calculate_potential_payout(10.0, 200) == 30.0

    def test_negative_odds_payout(self):
        # $20 at -150: profit ≈ $13.33 → total $33.33
        assert calculate_potential_payout(20.0, -150) == pytest.approx(33.33, abs=0.01)

    def test_zero_stake_zero_payout(self):
        assert calculate_potential_payout(0.0, +200) == 0.0

    def test_payout_includes_stake(self):
        """A winning bet pays back the stake plus profit, not profit alone."""
        payout = calculate_potential_payout(50.0, +100)
        assert payout > 50.0  # always greater than stake on a win
