"""
Unit tests for moneyball/model/scorer.py.

Pure scoring math: weighted sum → sigmoid → confidence with discounts +
predicted-total computation + top-factors extraction. The whole pipeline
runs without a DB, so this is a straight functional test.
"""

import pytest

from model.scorer import score_game


def _baseline_features(**overrides) -> dict:
    """Neutral feature set; tests can selectively override fields."""
    base = {
        "pitching_composite_delta": 0,
        "offense_composite_delta": 0,
        "bullpen_composite_delta": 0,
        "park_weather_factor": 0,
        "home_advantage": 0,
        "situational_factor": 0,
        "home_rpg": 4.3,
        "away_rpg": 4.3,
        "games_played": 162,
        "missing_advanced_stats": False,
        "lineups_confirmed": True,
    }
    base.update(overrides)
    return base


class TestScoreGameProbability:
    def test_neutral_features_pickem(self):
        result = score_game(_baseline_features())
        assert result["home_win_prob"] == pytest.approx(0.5)
        assert result["away_win_prob"] == pytest.approx(0.5)

    def test_home_advantage_lifts_home_prob(self):
        # WEIGHTS["home"] = 0.05 — small but non-zero lift
        result = score_game(_baseline_features(home_advantage=0.5))
        assert result["home_win_prob"] > 0.5

    def test_pitching_dominance_swings_home(self):
        # SIGMOID_SCALE was lowered from 2.5 to 1.2 (calibrated to MLB
        # favorite ceiling ~70-75% true win rate). Old sigmoid(2.5*0.4*2)
        # produced ~88%; new sigmoid(1.2*0.4*2) ~= 0.72, which is in line
        # with the league's historical favorite ceiling and no longer
        # systematically overconfident. Threshold relaxed accordingly.
        result = score_game(_baseline_features(pitching_composite_delta=2.0))
        assert result["home_win_prob"] > 0.65

    def test_pitching_disadvantage_swings_away(self):
        result = score_game(_baseline_features(pitching_composite_delta=-2.0))
        assert result["away_win_prob"] > 0.65

    def test_probabilities_sum_to_one(self):
        result = score_game(_baseline_features(
            pitching_composite_delta=1.2,
            offense_composite_delta=-0.4,
            bullpen_composite_delta=0.3,
        ))
        assert result["home_win_prob"] + result["away_win_prob"] == pytest.approx(1.0)


class TestScoreGameConfidence:
    def test_floor_at_30(self):
        result = score_game(_baseline_features())
        assert result["confidence"] >= 30

    def test_capped_at_100(self):
        result = score_game(_baseline_features(
            pitching_composite_delta=10,
            offense_composite_delta=10,
        ))
        assert result["confidence"] <= 100

    def test_early_season_discounts_confidence(self):
        full = score_game(_baseline_features(
            pitching_composite_delta=1.5, games_played=162))
        early = score_game(_baseline_features(
            pitching_composite_delta=1.5, games_played=5))
        assert early["confidence"] < full["confidence"]

    def test_missing_advanced_stats_discounts_confidence(self):
        full = score_game(_baseline_features(pitching_composite_delta=1.5))
        partial = score_game(_baseline_features(
            pitching_composite_delta=1.5, missing_advanced_stats=True))
        assert partial["confidence"] < full["confidence"]


class TestPredictedTotal:
    def test_baseline_rpg_doubled(self):
        # 4.3 + 4.3 = 8.6 → predicted_total ≈ 8.6
        result = score_game(_baseline_features())
        assert result["predicted_total"] == pytest.approx(8.6, abs=0.1)

    def test_park_factor_lifts_total(self):
        base = score_game(_baseline_features())
        coors = score_game(_baseline_features(park_factor_runs_adj=0.5))
        assert coors["predicted_total"] > base["predicted_total"]

    def test_temp_and_wind_combine(self):
        result = score_game(_baseline_features(
            wind_factor=0.5, temp_factor=0.5,
        ))
        # Result includes wind + temp lifts on top of baseline
        assert result["predicted_total"] > 8.6

    def test_umpire_half_weighted(self):
        """Umpire adj is only half-weighted — verify it has measurable but not
        dominant effect."""
        no_ump = score_game(_baseline_features())
        with_ump = score_game(_baseline_features(umpire_adj=1.0))  # ~5 runs raw
        # With 0.5 weight: lifts total by ~0.5
        diff = with_ump["predicted_total"] - no_ump["predicted_total"]
        assert 0.3 < diff < 1.0


class TestTopFactors:
    def test_strong_pitching_appears_in_factors(self):
        result = score_game(_baseline_features(pitching_composite_delta=1.5))
        labels = [f["label"] for f in result["top_factors"]]
        assert any("Pitching Edge" in lbl for lbl in labels)

    def test_negative_delta_labeled_away(self):
        result = score_game(_baseline_features(pitching_composite_delta=-1.5))
        labels = [f["label"] for f in result["top_factors"]]
        assert any("Away Pitching Edge" in lbl for lbl in labels)

    def test_streak_momentum_appears(self):
        # Labels were renamed in PR #1 to remove the misleading "home-specific
        # streak" framing — momentum is actually computed from a team's last 7
        # overall (home + away combined). New label format: "Home team hot
        # (last 7 overall)".
        result = score_game(_baseline_features(
            pitching_composite_delta=1.5, home_streak_momentum="hot"))
        labels = [f["label"] for f in result["top_factors"]]
        assert any("hot (last 7 overall)" in lbl for lbl in labels)

    def test_factors_sorted_by_absolute_impact(self):
        result = score_game(_baseline_features(
            pitching_composite_delta=1.5,
            offense_composite_delta=0.4,
            bullpen_composite_delta=0.4,
        ))
        impacts = [abs(f["impact"]) for f in result["top_factors"]]
        assert impacts == sorted(impacts, reverse=True)

    def test_factors_capped_at_4(self):
        result = score_game(_baseline_features(
            pitching_composite_delta=1.5,
            offense_composite_delta=1.5,
            bullpen_composite_delta=1.5,
            wind_factor=0.5,
            home_streak_momentum="hot",
            umpire_adj=0.05,
        ))
        assert len(result["top_factors"]) <= 4

    def test_pitcher_friendly_umpire_labeled_correctly(self):
        result = score_game(_baseline_features(umpire_adj=-0.05))
        labels = [f["label"] for f in result["top_factors"]]
        assert any("Pitcher-Friendly Umpire" in lbl for lbl in labels)


class TestRawScoreReturned:
    def test_raw_score_in_output(self):
        result = score_game(_baseline_features(pitching_composite_delta=0.5))
        assert "raw_score" in result
        assert result["raw_score"] > 0  # positive home edge → positive raw


class TestUmpireFactor:
    def test_pitcher_friendly_umpire_appears(self):
        result = score_game(_baseline_features(umpire_adj=-0.05))
        labels = [f["label"] for f in result["top_factors"]]
        assert any("Pitcher-Friendly Umpire" in lbl for lbl in labels)

    def test_neutral_umpire_no_factor(self):
        result = score_game(_baseline_features(umpire_adj=0.01))
        labels = [f["label"] for f in result["top_factors"]]
        assert not any("Umpire" in lbl for lbl in labels)


class TestStreakFactors:
    def test_home_cold_streak_negative_impact(self):
        result = score_game(_baseline_features(
            pitching_composite_delta=1.0,  # bring in some other factor
            home_streak_momentum="cold"))
        labels = [f["label"] for f in result["top_factors"]]
        impacts = {f["label"]: f["impact"] for f in result["top_factors"]}
        assert any("Home team cold" in lbl for lbl in labels)
        for lbl, impact in impacts.items():
            if "Home team cold" in lbl:
                assert impact < 0

    def test_away_hot_streak(self):
        result = score_game(_baseline_features(
            pitching_composite_delta=1.0,
            away_streak_momentum="hot"))
        labels = [f["label"] for f in result["top_factors"]]
        assert any("Away team hot" in lbl for lbl in labels)

    def test_away_cold_streak(self):
        result = score_game(_baseline_features(
            pitching_composite_delta=1.0,
            away_streak_momentum="cold"))
        labels = [f["label"] for f in result["top_factors"]]
        assert any("Away team cold" in lbl for lbl in labels)


class TestUnconfirmedLineups:
    def test_unconfirmed_lineups_does_not_crash(self):
        # Default discount for unconfirmed lineups is 0, but exercise the path
        result = score_game(_baseline_features(
            pitching_composite_delta=1.5,
            lineups_confirmed=False,
        ))
        # Confidence still produced
        assert 30 <= result["confidence"] <= 100
