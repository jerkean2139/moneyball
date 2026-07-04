"""Unit tests for moneyball/strategy/risk.py."""

import pytest

from strategy.risk import rate_risk, risk_label


class TestRateRisk:
    def test_lock_high_confidence_high_edge(self):
        # 90% conf + 10% edge → score 1 (Lock)
        pick = {"confidence": 90, "edge_pct": 0.10, "bet_type": "moneyline"}
        assert rate_risk(pick) == 1

    def test_strong_tier(self):
        pick = {"confidence": 78, "edge_pct": 0.07, "bet_type": "moneyline"}
        assert rate_risk(pick) == 2

    def test_standard_tier(self):
        pick = {"confidence": 60, "edge_pct": 0.04, "bet_type": "moneyline"}
        assert rate_risk(pick) == 3

    def test_risky_tier_when_below_thresholds(self):
        pick = {"confidence": 50, "edge_pct": 0.01, "bet_type": "moneyline"}
        assert rate_risk(pick) == 4

    def test_parlay_adds_two(self):
        pick = {"confidence": 90, "edge_pct": 0.10, "bet_type": "parlay"}
        assert rate_risk(pick) == 3  # 1 + 2

    def test_prop_adds_one(self):
        pick = {"confidence": 90, "edge_pct": 0.10, "bet_type": "prop"}
        assert rate_risk(pick) == 2

    def test_run_line_adds_one(self):
        pick = {"confidence": 90, "edge_pct": 0.10, "bet_type": "run_line"}
        assert rate_risk(pick) == 2

    def test_capped_at_5(self):
        # Worst tier (4) + parlay (+2) = 6 — must cap at 5
        pick = {"confidence": 50, "edge_pct": 0.0, "bet_type": "parlay"}
        assert rate_risk(pick) == 5

    def test_missing_fields_use_defaults(self):
        # Empty pick uses defaults: conf=50, edge=0, bet_type='moneyline'
        # → 4 (no tier matches) + 0 (moneyline) = 4
        assert rate_risk({}) == 4


class TestRiskLabel:
    @pytest.mark.parametrize("rating,label", [
        (1, "Lock"),
        (2, "Strong"),
        (3, "Standard"),
        (4, "Risky"),
        (5, "Longshot"),
        (0, "Unknown"),
        (99, "Unknown"),
    ])
    def test_label_mapping(self, rating, label):
        assert risk_label(rating) == label
