"""
Unit tests for moneyball/model/edge_finder.py.

Pure betting math — converts American odds to implied probability and
compares against the model's prediction. Sign errors here cascade into
every pick decision.
"""

import pytest

from model.edge_finder import american_to_implied, find_all_edges, find_edge


class TestAmericanToImplied:
    @pytest.mark.parametrize("odds,expected", [
        # Even money
        (100,   0.5),
        (-100,  0.5),
        # Favorites
        (-200,  2/3),
        (-150,  150 / 250),
        # Underdogs
        (200,   100 / 300),
        (150,   100 / 250),
    ])
    def test_known_conversions(self, odds, expected):
        assert american_to_implied(odds) == pytest.approx(expected, abs=0.001)

    def test_extreme_favorite(self):
        # -1000 → 1000 / 1100 ≈ 0.909
        assert american_to_implied(-1000) == pytest.approx(0.909, abs=0.001)

    def test_extreme_underdog(self):
        # +1000 → 100 / 1100 ≈ 0.091
        assert american_to_implied(1000) == pytest.approx(0.091, abs=0.001)


class TestFindEdge:
    def test_no_edge(self):
        # Model agrees with the book exactly
        edge = find_edge(0.5, 100)
        assert edge["edge_pct"] == 0.0
        assert edge["is_playable"] is False
        assert edge["edge_rating"] == "none"

    def test_strong_edge(self):
        # Model says 70%, book has -100 (50% implied) → 20% edge
        edge = find_edge(0.7, 100)
        assert edge["edge_pct"] == pytest.approx(0.2, abs=0.001)
        assert edge["is_playable"] is True
        assert edge["edge_rating"] == "strong"

    def test_negative_edge_not_playable(self):
        # Model says 40%, book at +100 (50% implied) → -10% edge
        edge = find_edge(0.4, 100)
        assert edge["edge_pct"] < 0
        assert edge["is_playable"] is False

    def test_marginal_edge_rating(self):
        # 3% edge → marginal
        edge = find_edge(0.53, 100)
        assert edge["edge_rating"] == "marginal"

    def test_moderate_edge_rating(self):
        # 6% edge → moderate
        edge = find_edge(0.56, 100)
        assert edge["edge_rating"] == "moderate"

    def test_returns_rounded_values(self):
        edge = find_edge(0.6543, 100)
        # Both probs rounded to 4 decimal places
        assert isinstance(edge["model_prob"], float)
        assert edge["model_prob"] == 0.6543


class TestFindAllEdges:
    def test_h2h_picks_up_outcome_prob(self):
        prediction = {
            "_prob_for_outcome": {"NYY": 0.7, "BOS": 0.3},
            "predicted_total": 8.5,
        }
        odds = [
            {"market": "h2h", "outcome": "NYY", "price": -110, "book": "DK"},
            {"market": "h2h", "outcome": "BOS", "price": +110, "book": "DK"},
        ]
        edges = find_all_edges(prediction, odds)
        # Only NYY has positive edge (0.7 vs ~0.524 implied)
        assert len(edges) == 1
        assert edges[0]["outcome"] == "NYY"
        assert edges[0]["edge_pct"] > 0

    def test_totals_over_with_strong_prediction(self):
        prediction = {
            "_prob_for_outcome": {},
            "predicted_total": 10.0,  # well over 8.5
        }
        odds = [
            {"market": "totals", "outcome": "Over",  "price": -110, "point": 8.5, "book": "DK"},
            {"market": "totals", "outcome": "Under", "price": -110, "point": 8.5, "book": "DK"},
        ]
        edges = find_all_edges(prediction, odds)
        assert any(e["outcome"].startswith("Over 8.5") for e in edges)
        # Under should not appear
        assert not any(e["outcome"].startswith("Under") for e in edges)

    def test_totals_under_with_low_prediction(self):
        prediction = {"_prob_for_outcome": {}, "predicted_total": 6.0}
        odds = [
            {"market": "totals", "outcome": "Over",  "price": -110, "point": 8.5, "book": "DK"},
            {"market": "totals", "outcome": "Under", "price": -110, "point": 8.5, "book": "DK"},
        ]
        edges = find_all_edges(prediction, odds)
        assert any(e["outcome"].startswith("Under 8.5") for e in edges)

    def test_close_total_no_edge(self):
        # Predicted total within 0.5 of book total → no edge
        prediction = {"_prob_for_outcome": {}, "predicted_total": 8.6}
        odds = [
            {"market": "totals", "outcome": "Over",  "price": -110, "point": 8.5, "book": "DK"},
            {"market": "totals", "outcome": "Under", "price": -110, "point": 8.5, "book": "DK"},
        ]
        edges = find_all_edges(prediction, odds)
        # No edge because |6.0 - 8.5| < 0.5 threshold
        assert all(e.get("market") != "totals" for e in edges)

    def test_results_sorted_by_edge_descending(self):
        prediction = {
            "_prob_for_outcome": {"A": 0.65, "B": 0.80},
            "predicted_total": 8.5,
        }
        odds = [
            {"market": "h2h", "outcome": "A", "price": +100, "book": "DK"},  # ~15% edge
            {"market": "h2h", "outcome": "B", "price": +100, "book": "FD"},  # ~30% edge
        ]
        edges = find_all_edges(prediction, odds)
        # Largest edge first
        assert edges[0]["outcome"] == "B"
        assert edges[0]["edge_pct"] > edges[1]["edge_pct"]

    def test_empty_odds_returns_empty(self):
        prediction = {"_prob_for_outcome": {}, "predicted_total": 8.5}
        assert find_all_edges(prediction, []) == []
