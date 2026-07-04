"""
Unit tests for moneyball/horses.py — horse-racing handicapper.

Covers per-factor functions, pace dynamics, post-position bias lookup,
softmax field scoring, overlay detection, and the formatted-card output.
"""
import pytest

from horses import (
    EDGE_OVERLAY_THRESHOLD,
    LEAGUE_AVG,
    WEIGHTS,
    _softmax,
    analyze_pace,
    class_factor,
    connections_factor,
    fit_factor,
    form_factor,
    format_card,
    implied_prob_from_american,
    pace_factor,
    post_factor,
    score_field,
    score_horse,
    speed_factor,
    value_picks,
)


def _h(**overrides):
    """Build a synthetic horse dict with sensible defaults."""
    base = {
        "name": "TestHorse", "post": 5, "ml_odds": 500,
        "jockey": "J", "trainer": "T",
        "running_style": "P",
        "speed_fig": 95, "class_rating": 90,
        "last_3_finishes": [3, 2, 4], "days_since": 21,
        "distance_fit": 0.0, "surface_fit": 0.0,
        "trainer_win_pct": 0.15, "jockey_win_pct": 0.15,
    }
    base.update(overrides)
    return base


_DERBY_CTX = {
    "track": "Churchill Downs", "race_number": 12,
    "distance_furlongs": 10.0, "surface": "dirt",
    "field_size": 20, "race_class": "G1",
}


# ── Helpers ─────────────────────────────────────────────────────────────────


class TestSoftmax:
    def test_sums_to_one(self):
        out = _softmax([1.0, 2.0, 0.5, -0.5])
        assert sum(out) == pytest.approx(1.0, abs=1e-6)

    def test_higher_score_higher_prob(self):
        out = _softmax([0.0, 1.0, 2.0])
        assert out[0] < out[1] < out[2]

    def test_empty(self):
        assert _softmax([]) == []

    def test_all_equal_uniform(self):
        out = _softmax([1.0, 1.0, 1.0, 1.0])
        for p in out:
            assert p == pytest.approx(0.25)


class TestImpliedProb:
    @pytest.mark.parametrize("odds,expected", [
        (-110, 110 / 210),
        (-200, 2 / 3),
        (+200, 1 / 3),
        (+500, 1 / 6),
        (+100, 0.5),
    ])
    def test_known(self, odds, expected):
        assert implied_prob_from_american(odds) == pytest.approx(expected, abs=1e-4)


# ── Per-factor functions ───────────────────────────────────────────────────


class TestSpeedFactor:
    def test_average_horse_zero(self):
        assert speed_factor(_h(speed_fig=95), 95.0, 5.0) == 0.0

    def test_above_average_positive(self):
        assert speed_factor(_h(speed_fig=105), 95.0, 5.0) == 2.0  # capped

    def test_capped_at_two(self):
        assert speed_factor(_h(speed_fig=200), 95.0, 5.0) == 2.0

    def test_missing_returns_zero(self):
        assert speed_factor(_h(speed_fig=None), 95.0, 5.0) == 0.0

    def test_zero_std_returns_zero(self):
        assert speed_factor(_h(speed_fig=100), 95.0, 0.0) == 0.0


class TestClassFactor:
    def test_above_field_positive(self):
        assert class_factor(_h(class_rating=110), 100.0, 10.0) > 0

    def test_capped(self):
        assert class_factor(_h(class_rating=10000), 100.0, 10.0) == 2.0


class TestFormFactor:
    def test_recent_winner_positive(self):
        # Most recent finish weighted heaviest
        assert form_factor(_h(last_3_finishes=[1, 4, 5])) > 0

    def test_recent_off_the_board_negative_or_zero(self):
        f = form_factor(_h(last_3_finishes=[8, 8, 7]))
        assert f < 0

    def test_long_layoff_penalty(self):
        good = form_factor(_h(last_3_finishes=[1, 2, 1], days_since=21))
        long_off = form_factor(_h(last_3_finishes=[1, 2, 1], days_since=200))
        assert long_off < good

    def test_short_wheel_penalty(self):
        normal = form_factor(_h(last_3_finishes=[1, 2, 3], days_since=21))
        wheel = form_factor(_h(last_3_finishes=[1, 2, 3], days_since=4))
        assert wheel < normal

    def test_clamped_to_minus_one_one(self):
        f = form_factor(_h(last_3_finishes=[1, 1, 1], days_since=21))
        assert -1.0 <= f <= 1.0

    def test_empty_finishes_zero(self):
        assert form_factor(_h(last_3_finishes=[])) == 0.0


class TestFitFactor:
    def test_average(self):
        assert fit_factor(_h(distance_fit=0.6, surface_fit=0.4)) == pytest.approx(0.5)

    def test_negative_when_both_negative(self):
        assert fit_factor(_h(distance_fit=-0.4, surface_fit=-0.6)) < 0


class TestPostFactor:
    def test_derby_inside_post_negative(self):
        assert post_factor(_h(post=1), _DERBY_CTX) < 0

    def test_derby_far_outside_post_negative(self):
        assert post_factor(_h(post=20), _DERBY_CTX) < 0

    def test_derby_middle_post_positive(self):
        assert post_factor(_h(post=7), _DERBY_CTX) > 0

    def test_short_turf_inside_positive(self):
        ctx = {"surface": "turf", "distance_furlongs": 6.0, "field_size": 10}
        assert post_factor(_h(post=1), ctx) > 0

    def test_missing_post_zero(self):
        h = _h()
        h.pop("post")
        assert post_factor(h, _DERBY_CTX) == 0.0


class TestConnectionsFactor:
    def test_above_average_team_positive(self):
        h = _h(trainer_win_pct=0.25, jockey_win_pct=0.22)
        assert connections_factor(h) > 0

    def test_below_average_team_negative(self):
        h = _h(trainer_win_pct=0.05, jockey_win_pct=0.06)
        assert connections_factor(h) < 0


# ── Pace analysis ──────────────────────────────────────────────────────────


class TestPaceScenario:
    def test_pace_meltdown_when_many_speed(self):
        # 5 of 10 are E → meltdown
        horses = [_h(running_style="E") for _ in range(5)] + \
                 [_h(running_style="P") for _ in range(2)] + \
                 [_h(running_style="S") for _ in range(3)]
        pace = analyze_pace(horses)
        assert pace["scenario"] == "pace_meltdown"
        assert pace["adjustments"]["E"] < 0
        assert pace["adjustments"]["S"] > 0

    def test_soft_pace_when_no_speed(self):
        horses = [_h(running_style="P") for _ in range(3)] + \
                 [_h(running_style="S") for _ in range(5)]
        pace = analyze_pace(horses)
        assert pace["scenario"] == "soft_pace"
        assert pace["adjustments"]["E"] > 0
        assert pace["adjustments"]["S"] < 0

    def test_balanced(self):
        # 2 E out of 10 (20%) — below the meltdown threshold and above the
        # soft-pace threshold = balanced scenario.
        horses = [_h(running_style="E") for _ in range(2)] + \
                 [_h(running_style="P") for _ in range(4)] + \
                 [_h(running_style="S") for _ in range(4)]
        pace = analyze_pace(horses)
        assert pace["scenario"] == "balanced"

    def test_pace_factor_reads_adjustment(self):
        pace = {"adjustments": {"E": +0.3, "P": +0.05, "S": -0.2}}
        assert pace_factor(_h(running_style="E"), pace) == 0.3
        assert pace_factor(_h(running_style="S"), pace) == -0.2

    def test_unknown_style_zero(self):
        pace = {"adjustments": {"E": +0.3}}
        assert pace_factor(_h(running_style="?"), pace) == 0.0


# ── Field scoring ──────────────────────────────────────────────────────────


def _build_field(n: int = 8):
    """Plausible mixed field for scoring tests."""
    horses = []
    for i in range(n):
        horses.append(_h(
            name=f"H{i+1}", post=i + 1, ml_odds=500 + i * 200,
            speed_fig=90 + i, class_rating=85 + i,
            running_style=("E", "P", "S")[i % 3],
            last_3_finishes=[(i % 6) + 1, ((i+1) % 6) + 1, ((i+2) % 6) + 1],
        ))
    return horses


class TestScoreField:
    def test_returns_one_entry_per_horse(self):
        field = _build_field(8)
        scored = score_field(field, _DERBY_CTX)
        assert len(scored) == 8

    def test_sorted_by_win_prob_desc(self):
        scored = score_field(_build_field(10), _DERBY_CTX)
        probs = [e["win_prob"] for e in scored]
        assert probs == sorted(probs, reverse=True)

    def test_probs_sum_to_one(self):
        scored = score_field(_build_field(10), _DERBY_CTX)
        total = sum(e["win_prob"] for e in scored)
        assert total == pytest.approx(1.0, abs=1e-3)

    def test_empty_field(self):
        assert score_field([], _DERBY_CTX) == []

    def test_overlay_flagged_when_model_above_ml(self):
        """A horse the model loves at long ML odds gets the overlay flag."""
        # Strong horse at +1000 ML (9% implied) — model should beat that
        horses = [
            _h(name="Champion", post=5, ml_odds=1000,
               speed_fig=110, class_rating=110,
               last_3_finishes=[1, 1, 1], running_style="P",
               distance_fit=0.7, surface_fit=0.7,
               trainer_win_pct=0.25, jockey_win_pct=0.22),
            _h(name="Mid",     post=6, ml_odds=200,  speed_fig=90),
            _h(name="Mid2",    post=7, ml_odds=200,  speed_fig=90),
            _h(name="Mid3",    post=8, ml_odds=200,  speed_fig=90),
        ]
        scored = score_field(horses, _DERBY_CTX, temperature=0.5)
        champ = next(e for e in scored if e["name"] == "Champion")
        assert champ["edge_pct"] > 0
        # Should likely flag as overlay
        assert champ["is_overlay"] is True
        # Edge calculation correct
        assert champ["edge_pct"] == pytest.approx(
            champ["win_prob"] - champ["implied_prob"], abs=0.001)

    def test_no_ml_no_edge_fields(self):
        horses = [_h(name="H1", ml_odds=None), _h(name="H2", ml_odds=None)]
        # remove ml_odds entirely so the .get() returns None
        for h in horses:
            h.pop("ml_odds", None)
        scored = score_field(horses, _DERBY_CTX)
        for entry in scored:
            assert "edge_pct" not in entry
            assert "implied_prob" not in entry

    def test_fair_odds_consistent(self):
        scored = score_field(_build_field(6), _DERBY_CTX)
        for entry in scored:
            p = entry["win_prob"]
            fair = entry.get("fair_odds")
            if fair is None:
                continue
            implied = implied_prob_from_american(fair)
            assert implied == pytest.approx(p, abs=0.02)

    def test_factors_breakdown_present(self):
        scored = score_field(_build_field(5), _DERBY_CTX)
        for entry in scored:
            assert set(entry["factors"].keys()) == set(WEIGHTS.keys())


# ── Value picks + formatting ────────────────────────────────────────────────


class TestValuePicks:
    def test_returns_only_overlays(self):
        scored = [
            {"name": "A", "edge_pct": 0.10, "is_overlay": True,  "post": 1, "ml_odds": 500, "win_prob": 0.30, "implied_prob": 0.20},
            {"name": "B", "edge_pct": -0.05, "is_overlay": False, "post": 2, "ml_odds": 200, "win_prob": 0.20, "implied_prob": 0.25},
            {"name": "C", "edge_pct": 0.07, "is_overlay": True,  "post": 3, "ml_odds": 800, "win_prob": 0.18, "implied_prob": 0.11},
        ]
        picks = value_picks(scored, top_n=5)
        names = [p["name"] for p in picks]
        assert "B" not in names
        # Sorted by edge desc
        assert names[0] == "A"

    def test_top_n_caps(self):
        scored = [
            {"name": chr(65 + i), "edge_pct": 0.20 - i * 0.01, "is_overlay": True,
             "post": i + 1, "ml_odds": 500, "win_prob": 0.10, "implied_prob": 0.05}
            for i in range(8)
        ]
        assert len(value_picks(scored, top_n=3)) == 3


class TestFormatCard:
    def test_renders_header_and_table(self):
        scored = score_field(_build_field(6), _DERBY_CTX)
        out = format_card(scored, _DERBY_CTX)
        assert "Churchill Downs" in out
        assert "Race 12" in out
        # Each horse name appears
        for entry in scored:
            assert entry["name"] in out

    def test_overlay_star_appears(self):
        # Force a clear overlay
        horses = [
            _h(name="Star", post=5, ml_odds=2000,
               speed_fig=120, class_rating=120,
               last_3_finishes=[1, 1, 1], running_style="P",
               trainer_win_pct=0.30, jockey_win_pct=0.30),
            _h(name="Filler1", post=6, ml_odds=200, speed_fig=85),
            _h(name="Filler2", post=7, ml_odds=200, speed_fig=85),
            _h(name="Filler3", post=8, ml_odds=200, speed_fig=85),
        ]
        scored = score_field(horses, _DERBY_CTX, temperature=0.4)
        out = format_card(scored, _DERBY_CTX)
        assert "★" in out
        assert "VALUE PLAYS" in out

    def test_no_horses(self):
        assert format_card([], _DERBY_CTX) == "No horses to score."
