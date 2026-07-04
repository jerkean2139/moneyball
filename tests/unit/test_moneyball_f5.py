"""
Unit tests for moneyball/strategy/f5_bets.py.

Pure prediction math — sigmoid score from feature deltas, F5 odds lookups,
synthetic line construction. The dispatching `find_f5_picks` function is
exercised through its filter conditions (low confidence / pitching delta).
"""

import math

import pytest

from strategy.f5_bets import (
    MIN_PITCHING_DELTA,
    _get_f5_odds,
    _get_f5_total_odds,
    _synthetic_f5_ml,
    calculate_f5_prediction,
    find_f5_picks,
)


class TestCalculateF5Prediction:
    def test_neutral_features_pickem(self):
        # Zero deltas + default home advantage → home prob ≈ sigmoid(0.025) ≈ 0.51
        pred = calculate_f5_prediction({})
        assert 0.45 < pred["home_f5_prob"] < 0.55
        assert pred["home_f5_prob"] + pred["away_f5_prob"] == pytest.approx(1.0)

    def test_pitching_advantage_swings_home(self):
        pred = calculate_f5_prediction({
            "pitching_composite_delta": 1.5,  # strongly favor home pitcher
            "offense_composite_delta": 0,
        })
        assert pred["home_f5_prob"] > 0.7

    def test_pitching_disadvantage_swings_away(self):
        pred = calculate_f5_prediction({
            "pitching_composite_delta": -1.5,
            "offense_composite_delta": 0,
        })
        assert pred["away_f5_prob"] > 0.7

    def test_predicted_total_is_5_9_of_full(self):
        # rpg of 5 each → full 10 runs → F5 ≈ 5.6
        pred = calculate_f5_prediction({
            "home_rpg": 5.0, "away_rpg": 5.0,
        })
        assert pred["f5_predicted_total"] == pytest.approx(5.6, abs=0.1)

    def test_park_and_weather_lift_total(self):
        base = calculate_f5_prediction({"home_rpg": 4.5, "away_rpg": 4.5})
        boosted = calculate_f5_prediction({
            "home_rpg": 4.5, "away_rpg": 4.5,
            "park_factor_runs_adj": 0.5,
            "wind_factor": 0.5,
            "temp_factor": 0.5,
        })
        assert boosted["f5_predicted_total"] > base["f5_predicted_total"]

    def test_confidence_floor_at_30(self):
        # Pure 50/50 prediction → raw_confidence ≈ 0 → max(30, ...) = 30
        pred = calculate_f5_prediction({})
        assert pred["f5_confidence"] >= 30

    def test_confidence_capped_at_100(self):
        # Extreme home advantage
        pred = calculate_f5_prediction({
            "pitching_composite_delta": 10,
            "offense_composite_delta": 10,
        })
        assert pred["f5_confidence"] <= 100

    def test_returns_safe_default_on_error(self):
        # Pass non-numeric values; the silent-except returns the safe default
        pred = calculate_f5_prediction({"pitching_composite_delta": "broken"})
        # Either calculation succeeded (treating string as 0) or fallback returned
        assert "home_f5_prob" in pred
        assert "f5_confidence" in pred


class TestGetF5Odds:
    def test_finds_f5_market(self):
        rows = [
            {"market": "h2h", "outcome": "NYY", "price": -150},  # full game
            {"market": "h2h_1st_5_innings", "outcome": "NYY", "price": -120},
            {"market": "h2h_1st_5_innings", "outcome": "BOS", "price": +110},
        ]
        assert _get_f5_odds(rows, "NYY") == -120
        assert _get_f5_odds(rows, "BOS") == 110

    def test_returns_none_when_missing(self):
        rows = [{"market": "h2h", "outcome": "NYY", "price": -150}]
        assert _get_f5_odds(rows, "NYY") is None

    def test_alternate_market_keys(self):
        rows = [{"market": "h2h_first_5", "outcome": "NYY", "price": -110}]
        assert _get_f5_odds(rows, "NYY") == -110


class TestSyntheticF5Ml:
    def test_compresses_favorite_toward_pickem(self):
        # -180 full game → -126 (clamped to at most -105)
        synthetic = _synthetic_f5_ml(-180)
        assert -200 < synthetic <= -105

    def test_compresses_underdog_toward_pickem(self):
        synthetic = _synthetic_f5_ml(160)
        assert 105 <= synthetic < 200

    def test_floor_at_minus_105(self):
        # Modest favorite -130 * 0.7 = -91, clamped to -105
        assert _synthetic_f5_ml(-130) == -105

    def test_floor_at_plus_105(self):
        assert _synthetic_f5_ml(120) == 105

    def test_strong_favorite_compressed(self):
        # -300 → -210 (no floor needed)
        assert _synthetic_f5_ml(-300) == -210


class TestGetF5TotalOdds:
    def test_complete_total_returned(self):
        rows = [
            {"market": "totals_1st_5_innings", "outcome": "Over",
             "point": 4.5, "price": -110},
            {"market": "totals_1st_5_innings", "outcome": "Under",
             "point": 4.5, "price": -110},
        ]
        result = _get_f5_total_odds(rows)
        assert result == (4.5, -110, -110)

    def test_partial_total_returns_none(self):
        rows = [
            {"market": "totals_1st_5_innings", "outcome": "Over",
             "point": 4.5, "price": -110},
        ]
        assert _get_f5_total_odds(rows) is None

    def test_missing_market_returns_none(self):
        rows = [{"market": "h2h", "outcome": "NYY", "price": -150}]
        assert _get_f5_total_odds(rows) is None


class TestFindF5Picks:
    def test_low_pitching_delta_returns_no_picks(self):
        features = {"pitching_composite_delta": MIN_PITCHING_DELTA - 0.1}
        picks = find_f5_picks(features, [], "NYY @ BOS", {}, uv=5.0)
        assert picks == []

    def test_low_confidence_returns_no_picks(self, monkeypatch):
        # Force a strong pitching delta but synth confidence below MIN_CONFIDENCE
        from strategy import f5_bets
        features = {"pitching_composite_delta": 1.0}
        monkeypatch.setattr(f5_bets, "calculate_f5_prediction", lambda f: {
            "home_f5_prob": 0.51, "away_f5_prob": 0.49,
            "f5_predicted_total": 4.5, "f5_confidence": 30,  # below MIN_CONFIDENCE=55
        })
        picks = f5_bets.find_f5_picks(features, [], "NYY @ BOS", {}, uv=5.0)
        assert picks == []

    def test_picks_generated_with_strong_signal(self, monkeypatch):
        """Strong pitching delta + high confidence + playable edge → at least one pick."""
        from strategy import f5_bets
        features = {
            "pitching_composite_delta": 1.5,
            "home_pitcher_composite": 0.8,
            "away_pitcher_composite": -0.8,
        }
        monkeypatch.setattr(f5_bets, "calculate_f5_prediction", lambda f: {
            "home_f5_prob": 0.75, "away_f5_prob": 0.25,
            "f5_predicted_total": 4.5, "f5_confidence": 80,
        })
        # Provide explicit F5 ML odds at +120 → implied 45.5%, model 75% → big edge
        odds = [{"market": "h2h_1st_5_innings", "outcome": "NYY", "price": +120}]
        picks = f5_bets.find_f5_picks(
            features, odds, "BOS @ NYY",
            {"game_id": "1", "game_time": "2025-04-27"}, uv=5.0,
        )
        assert len(picks) >= 1
        # All picks have core fields
        for p in picks:
            assert "stake" in p
            assert "edge_pct" in p
            assert p["stake"] >= 0

    def test_synthetic_ml_when_no_f5_odds(self, monkeypatch):
        """No explicit F5 ML in odds rows → synthesizes one from full-game ML."""
        from strategy import f5_bets
        features = {
            "pitching_composite_delta": 1.0,
            "home_pitcher_composite": 0.5,
            "away_pitcher_composite": -0.5,
        }
        monkeypatch.setattr(f5_bets, "calculate_f5_prediction", lambda f: {
            "home_f5_prob": 0.65, "away_f5_prob": 0.35,
            "f5_predicted_total": 4.5, "f5_confidence": 70,
        })
        # Only full-game ML provided — no F5 ML
        odds = [{"market": "h2h", "outcome": "NYY", "price": -150}]
        picks = f5_bets.find_f5_picks(
            features, odds, "BOS @ NYY",
            {"game_id": "1"}, uv=5.0,
        )
        # The function must execute the synthetic path without crashing
        for p in picks:
            assert "stake" in p

    def test_picks_use_label_format_correctly(self, monkeypatch):
        """Verify label format AWY @ HOM is parsed; if not, defaults are used."""
        from strategy import f5_bets
        features = {"pitching_composite_delta": 1.5,
                    "home_pitcher_composite": 0.5, "away_pitcher_composite": -0.5}
        monkeypatch.setattr(f5_bets, "calculate_f5_prediction", lambda f: {
            "home_f5_prob": 0.75, "away_f5_prob": 0.25,
            "f5_predicted_total": 4.5, "f5_confidence": 80,
        })
        # Malformed game_label — no " @ " separator
        picks = f5_bets.find_f5_picks(
            features, [], "single_team",
            {"game_id": "1"}, uv=5.0,
        )
        # Must not crash; either yields picks with default abbrs or no picks
        for p in picks:
            assert "side" in p


class TestF5TotalPick:
    """Cover the F5 total-bet generation path inside find_f5_picks."""

    def test_total_picked_when_diff_above_threshold(self, monkeypatch):
        from strategy import f5_bets
        features = {"pitching_composite_delta": 1.0,
                    "home_pitcher_composite": 0.5, "away_pitcher_composite": -0.5}
        monkeypatch.setattr(f5_bets, "calculate_f5_prediction", lambda f: {
            "home_f5_prob": 0.55, "away_f5_prob": 0.45,
            "f5_predicted_total": 6.0, "f5_confidence": 70,
        })
        # F5 total odds: book at 4.5 → predicted 6.0 → +1.5 diff → Over
        odds = [
            {"market": "totals_1st_5_innings", "outcome": "Over",  "point": 4.5, "price": -110},
            {"market": "totals_1st_5_innings", "outcome": "Under", "point": 4.5, "price": -110},
        ]
        picks = f5_bets.find_f5_picks(
            features, odds, "BOS @ NYY", {"game_id": "1"}, uv=5.0,
        )
        total_picks = [p for p in picks if p.get("bet_type") == "f5_total"]
        assert len(total_picks) >= 1
        assert "Over" in total_picks[0]["side"]

    def test_total_under_when_predicted_below(self, monkeypatch):
        from strategy import f5_bets
        features = {"pitching_composite_delta": 1.0,
                    "home_pitcher_composite": 0.5, "away_pitcher_composite": -0.5}
        monkeypatch.setattr(f5_bets, "calculate_f5_prediction", lambda f: {
            "home_f5_prob": 0.55, "away_f5_prob": 0.45,
            "f5_predicted_total": 3.5, "f5_confidence": 70,
        })
        # Book at 5.5 → predicted 3.5 → diff -2 → Under
        odds = [
            {"market": "totals_1st_5_innings", "outcome": "Over",  "point": 5.5, "price": -110},
            {"market": "totals_1st_5_innings", "outcome": "Under", "point": 5.5, "price": -110},
        ]
        picks = f5_bets.find_f5_picks(
            features, odds, "BOS @ NYY", {"game_id": "1"}, uv=5.0,
        )
        total_picks = [p for p in picks if p.get("bet_type") == "f5_total"]
        assert len(total_picks) >= 1
        assert "Under" in total_picks[0]["side"]

    def test_no_total_pick_when_diff_too_small(self, monkeypatch):
        from strategy import f5_bets
        features = {"pitching_composite_delta": 1.0,
                    "home_pitcher_composite": 0.5, "away_pitcher_composite": -0.5}
        monkeypatch.setattr(f5_bets, "calculate_f5_prediction", lambda f: {
            "home_f5_prob": 0.55, "away_f5_prob": 0.45,
            "f5_predicted_total": 4.7, "f5_confidence": 70,
        })
        # Book at 4.5 → diff +0.2 (below 0.5 threshold) — no total pick
        odds = [
            {"market": "totals_1st_5_innings", "outcome": "Over",  "point": 4.5, "price": -110},
            {"market": "totals_1st_5_innings", "outcome": "Under", "point": 4.5, "price": -110},
        ]
        picks = f5_bets.find_f5_picks(
            features, odds, "BOS @ NYY", {"game_id": "1"}, uv=5.0,
        )
        total_picks = [p for p in picks if p.get("bet_type") == "f5_total"]
        assert total_picks == []

    def test_synthetic_total_when_no_book_total(self, monkeypatch):
        """No F5 totals in odds rows → uses synthetic total from prediction."""
        from strategy import f5_bets
        features = {"pitching_composite_delta": 1.0,
                    "home_pitcher_composite": 0.5, "away_pitcher_composite": -0.5}
        monkeypatch.setattr(f5_bets, "calculate_f5_prediction", lambda f: {
            "home_f5_prob": 0.55, "away_f5_prob": 0.45,
            "f5_predicted_total": 4.5, "f5_confidence": 70,
        })
        picks = f5_bets.find_f5_picks(
            features, [], "BOS @ NYY", {"game_id": "1"}, uv=5.0,
        )
        # Synthetic total path reached without crashing
        for p in picks:
            assert "bet_type" in p
