"""
Unit tests for moneyball/model/features.py.

z_score, regress_to_mean, build_pitcher_composite, build_feature_vector.
All pure (no DB calls in these functions despite the module-level import).
Bugs here cascade silently into every prediction.
"""

import pytest

from model.features import (
    LEAGUE_AVG,
    build_feature_vector,
    build_pitcher_composite,
    regress_to_mean,
    z_score,
)


class TestZScore:
    def test_at_league_average_is_zero(self):
        assert z_score(LEAGUE_AVG["era"], LEAGUE_AVG["era"]) == 0.0

    def test_above_average_positive(self):
        # Higher OPS = better (lower_is_better=False)
        z = z_score(0.800, LEAGUE_AVG["ops"])
        assert z > 0

    def test_lower_is_better_inverts_sign(self):
        # ERA below league average = better → positive z when inverted
        z = z_score(3.0, LEAGUE_AVG["era"], lower_is_better=True)
        assert z > 0

    def test_none_returns_zero(self):
        assert z_score(None, LEAGUE_AVG["era"]) == 0.0

    def test_zero_league_avg_safe(self):
        # std falls back to 1.0 when league_avg is 0 — no DivByZero
        assert z_score(0.5, 0) == pytest.approx(0.5)


class TestRegressToMean:
    def test_few_starts_pulled_to_mean(self):
        # 1 start → blend = 1/3 ≈ 0.33 own, 0.67 mean
        result = regress_to_mean(2.0, LEAGUE_AVG["era"], games_started=1)
        # Heavy pull toward 4.10
        assert abs(result - LEAGUE_AVG["era"]) < abs(2.0 - LEAGUE_AVG["era"])

    def test_many_starts_keeps_own_value(self):
        # 30 starts → blend = 30/32 ≈ 0.94 own
        result = regress_to_mean(2.0, LEAGUE_AVG["era"], games_started=30)
        assert abs(result - 2.0) < abs(result - LEAGUE_AVG["era"])

    def test_none_passes_through(self):
        assert regress_to_mean(None, LEAGUE_AVG["era"], 10) is None


class TestBuildPitcherComposite:
    def test_dominant_pitcher_positive_score(self):
        elite = {
            "fip": 2.50, "xfip": 2.80, "k_pct": 0.35,
            "hard_hit_pct": 0.28, "bb_pct": 0.05,
            "games_started": 30,
        }
        score = build_pitcher_composite(elite)
        assert score > 1.0

    def test_poor_pitcher_negative_score(self):
        bad = {
            "fip": 5.50, "xfip": 5.80, "k_pct": 0.15,
            "hard_hit_pct": 0.45, "bb_pct": 0.13,
            "games_started": 30,
        }
        score = build_pitcher_composite(bad)
        assert score < -1.0

    def test_league_average_pitcher_near_zero(self):
        avg = {
            "fip": LEAGUE_AVG["fip"],
            "xfip": LEAGUE_AVG["xfip"],
            "k_pct": LEAGUE_AVG["k_pct"],
            "hard_hit_pct": LEAGUE_AVG["hard_hit_pct"],
            "bb_pct": LEAGUE_AVG["bb_pct"],
            "games_started": 30,
        }
        score = build_pitcher_composite(avg)
        assert abs(score) < 0.2

    def test_falls_back_to_per9_when_pct_missing(self):
        # Provide k_per_9 instead of k_pct — must not crash
        stats = {
            "fip": 3.5, "xfip": 3.5,
            "k_per_9": 9.5, "bb_per_9": 2.5,
            "hard_hit_pct": 0.35,
            "games_started": 20,
        }
        score = build_pitcher_composite(stats)
        # Just verify it produces a finite number
        assert isinstance(score, float)

    def test_zero_games_started_does_not_crash(self):
        stats = {
            "fip": 4.0, "xfip": 4.0, "k_pct": 0.22,
            "hard_hit_pct": 0.38, "bb_pct": 0.085,
            "games_started": 0,
        }
        # Implementation uses max(1, ...) so this is safe
        score = build_pitcher_composite(stats)
        assert isinstance(score, float)


class TestBuildFeatureVector:
    def _baseline_args(self) -> dict:
        return dict(
            game={"park_factor_runs": 1.0, "team_games_played": 162},
            home_pitcher={
                "fip": 3.5, "xfip": 3.5, "k_pct": 0.25,
                "hard_hit_pct": 0.35, "bb_pct": 0.07,
                "games_started": 20, "last_3_era": 3.5,
            },
            away_pitcher={
                "fip": 4.0, "xfip": 4.0, "k_pct": 0.22,
                "hard_hit_pct": 0.38, "bb_pct": 0.085,
                "games_started": 20, "last_3_era": 4.0,
            },
            home_batting={"ops": 0.730, "wrc_plus": 105, "runs_per_game": 4.5,
                          "last_7_runs_per_game": 4.6},
            away_batting={"ops": 0.700, "wrc_plus": 95, "runs_per_game": 4.1,
                          "last_7_runs_per_game": 4.0},
            home_bullpen={"era": 3.5, "last_7_innings": 15},
            away_bullpen={"era": 4.5, "last_7_innings": 15},
            weather={"temp_f": 72, "wind_mph": 5, "wind_dir": "calm"},
        )

    def test_required_keys_present(self):
        out = build_feature_vector(**self._baseline_args())
        required = {
            "pitching_composite_delta", "offense_composite_delta",
            "bullpen_composite_delta", "park_weather_factor",
            "home_advantage", "situational_factor",
            "home_rpg", "away_rpg", "pitcher_suppression_factor",
            "games_played", "missing_advanced_stats", "lineups_confirmed",
        }
        assert required.issubset(out.keys())

    def test_better_home_pitcher_positive_pitching_delta(self):
        out = build_feature_vector(**self._baseline_args())
        assert out["pitching_composite_delta"] > 0

    def test_better_home_offense_positive_offense_delta(self):
        out = build_feature_vector(**self._baseline_args())
        assert out["offense_composite_delta"] > 0

    def test_better_home_bullpen_positive_bullpen_delta(self):
        out = build_feature_vector(**self._baseline_args())
        # Home bullpen ERA 3.5 vs away 4.5 → home is better
        assert out["bullpen_composite_delta"] > 0

    def test_dome_zeros_wind_factor(self):
        args = self._baseline_args()
        args["weather"] = {"dome": True, "wind_mph": 30, "wind_dir": "out",
                           "temp_f": 72}
        out = build_feature_vector(**args)
        assert out["wind_factor"] == 0.0

    def test_strong_outbound_wind_lifts_total(self):
        # Wind labels are now park-orientation-aware (out_to_cf etc.) and the
        # magnitude scales with wind speed — see weather_client.classify_wind.
        # 15 mph out-to-CF → coefficient 0.7 × (15/15) = 0.7.
        args = self._baseline_args()
        args["weather"] = {"wind_mph": 15, "wind_dir": "out_to_cf",
                           "temp_f": 72}
        out = build_feature_vector(**args)
        assert out["wind_factor"] == pytest.approx(0.7, abs=1e-6)

    def test_strong_inbound_wind_suppresses_total(self):
        # 15 mph in-from-CF → coefficient -0.7 × (15/15) = -0.7.
        args = self._baseline_args()
        args["weather"] = {"wind_mph": 15, "wind_dir": "in_from_cf",
                           "temp_f": 72}
        out = build_feature_vector(**args)
        assert out["wind_factor"] == pytest.approx(-0.7, abs=1e-6)

    def test_hot_weather_lifts_total(self):
        args = self._baseline_args()
        args["weather"]["temp_f"] = 95
        out = build_feature_vector(**args)
        assert out["temp_factor"] == 0.3

    def test_cold_weather_suppresses_total(self):
        args = self._baseline_args()
        args["weather"]["temp_f"] = 40
        out = build_feature_vector(**args)
        assert out["temp_factor"] == -0.3

    def test_park_factor_above_one_lifts_park_adj(self):
        args = self._baseline_args()
        args["game"]["park_factor_runs"] = 1.10  # Coors-like
        out = build_feature_vector(**args)
        assert out["park_factor_runs_adj"] > 0

    def test_missing_advanced_stats_flagged(self):
        args = self._baseline_args()
        args["home_pitcher"]["fip"] = None
        out = build_feature_vector(**args)
        assert out["missing_advanced_stats"] is True

    def test_lineups_confirmed_when_both_true(self):
        out = build_feature_vector(
            **self._baseline_args(),
            home_lineup_confirmed=True, away_lineup_confirmed=True,
        )
        assert out["lineups_confirmed"] is True

    def test_lineups_confirmed_false_when_either_missing(self):
        out = build_feature_vector(
            **self._baseline_args(),
            home_lineup_confirmed=True, away_lineup_confirmed=False,
        )
        assert out["lineups_confirmed"] is False

    def test_streak_momentum_propagated(self):
        # Streak labels are still propagated for display in cards, but the
        # numeric coefficient on streak_adjustment is now 0 (audit I4 — public
        # studies find streakiness has near-zero predictive power for next-game
        # outcomes after controlling for opponent quality). So situational
        # should NOT swing on streaks alone.
        out = build_feature_vector(
            **self._baseline_args(),
            home_streaks={"momentum": "hot", "streak_adjustment": 0.5},
            away_streaks={"momentum": "cold", "streak_adjustment": -0.3},
        )
        assert out["home_streak_momentum"] == "hot"
        assert out["away_streak_momentum"] == "cold"
        # Streak coefficient zeroed — situational stays at 0 from streaks alone.
        assert out["situational_factor"] == pytest.approx(0.0, abs=1e-6)

    def test_umpire_adj_propagated(self):
        out = build_feature_vector(
            **self._baseline_args(),
            umpire={"ump_runs_per_game": 9.5},
        )
        # 9.5 vs baseline 8.8 → positive (hitter-friendly)
        assert out["umpire_adj"] > 0

    def test_clamping_prevents_outliers(self):
        """Clamp keeps deltas in [-2, 2] even when raw inputs blow up."""
        args = self._baseline_args()
        # Make away pitcher absurdly bad
        args["away_pitcher"] = {
            "fip": 9.0, "xfip": 9.0, "k_pct": 0.05,
            "hard_hit_pct": 0.55, "bb_pct": 0.20,
            "games_started": 30, "last_3_era": 9.0,
        }
        out = build_feature_vector(**args)
        assert -2.0 <= out["pitching_composite_delta"] <= 2.0
        assert -2.0 <= out["offense_composite_delta"] <= 2.0
        assert -2.0 <= out["bullpen_composite_delta"] <= 2.0

    def test_team_games_played_explicit_overrides_pitcher_estimate(self):
        args = self._baseline_args()
        args["game"]["team_games_played"] = 50
        out = build_feature_vector(**args)
        assert out["games_played"] == 50

    def test_team_games_played_falls_back_to_pitcher_starts(self):
        args = self._baseline_args()
        args["game"].pop("team_games_played")
        # Pitchers have games_started=20 → fallback ≈ min*5 = 100
        out = build_feature_vector(**args)
        assert out["games_played"] == 100
