"""
Unit tests for moneyball/chat_math.py.

Pure betting math — odds conversions, edge gap (model line vs placed line),
Kelly stake recompute, parlay combinations. Bugs here silently mis-advise
on every bet, so test the math hard.
"""
import pytest

from chat_math import (
    combine_parlay_odds,
    edge_gap,
    edge_pct,
    ev_per_dollar,
    explain_pick_math,
    fair_american_odds,
    implied_prob,
    kelly_stake_at_odds,
    parlay_ev,
    payout_per_dollar,
)


class TestImpliedProb:
    @pytest.mark.parametrize("odds,expected", [
        (-110, 110 / 210),
        (-200, 2 / 3),
        (-100, 0.5),
        (+100, 0.5),
        (+150, 100 / 250),
        (+200, 100 / 300),
    ])
    def test_known_conversions(self, odds, expected):
        assert implied_prob(odds) == pytest.approx(expected, abs=1e-4)

    def test_zero_odds_safe_default(self):
        # Matches the pickem default — never raises
        assert implied_prob(0) == 0.5


class TestFairAmericanOdds:
    @pytest.mark.parametrize("prob,expected", [
        (0.5, 100),         # pickem (sign just needs to flip cleanly)
        (0.6, -150),
        (0.4, 150),
        (2 / 3, -200),
        (1 / 3, 200),
    ])
    def test_round_trip_with_implied(self, prob, expected):
        # Use abs since +100 and -100 are both fair at 50%
        result = fair_american_odds(prob)
        assert abs(result) == abs(expected)

    def test_round_trip_consistency(self):
        for odds in [-200, -150, -110, -101, +110, +150, +200]:
            p = implied_prob(odds)
            back = fair_american_odds(p)
            # Should be very close to the original
            assert abs(back) == pytest.approx(abs(odds), abs=2)

    def test_invalid_probability_raises(self):
        with pytest.raises(ValueError):
            fair_american_odds(0.0)
        with pytest.raises(ValueError):
            fair_american_odds(1.0)


class TestPayoutAndEv:
    def test_payout_per_dollar(self):
        assert payout_per_dollar(-110) == pytest.approx(0.909, abs=0.001)
        assert payout_per_dollar(+150) == 1.5
        assert payout_per_dollar(-100) == 1.0
        assert payout_per_dollar(+100) == 1.0
        assert payout_per_dollar(0) == 0.0

    def test_ev_at_fair_odds_is_zero(self):
        # If model agrees with the book, EV per $1 should be 0
        for odds in [-150, -110, +110, +200]:
            p = implied_prob(odds)
            assert ev_per_dollar(p, odds) == pytest.approx(0.0, abs=0.001)

    def test_positive_edge_positive_ev(self):
        # Model: 60%, line: -110 (52.4%) → +EV
        ev = ev_per_dollar(0.60, -110)
        assert ev > 0
        # Roughly: 0.60 * 0.909 - 0.40 = 0.1454
        assert ev == pytest.approx(0.1454, abs=0.001)

    def test_negative_edge_negative_ev(self):
        ev = ev_per_dollar(0.40, -110)
        assert ev < 0


class TestEdgeGap:
    def test_no_edge_change_when_lines_match(self):
        gap = edge_gap(-110, -110, 0.60)
        assert gap["edge_lost_pct"] == 0.0
        assert gap["edge_retained_frac"] == 1.0
        assert gap["ev_lost_frac"] == 0.0

    def test_worse_line_loses_edge(self):
        # Model fired at -110, user placed at -125 (worse for them)
        gap = edge_gap(-110, -125, 0.60)
        assert gap["model_edge_pct"] > gap["placed_edge_pct"]
        assert gap["edge_lost_pct"] > 0
        assert 0 < gap["edge_retained_frac"] < 1

    def test_still_playable_threshold(self):
        # Model: 53%, fires at -110 (5.6% edge), MGM offers -135 (57.4% impl).
        # placed_edge = 53% - 57.4% = -4.4%, so still_playable = False
        gap = edge_gap(-110, -135, 0.53)
        assert gap["placed_edge_pct"] < 0
        assert gap["still_playable"] is False

    def test_ev_dollar_amounts_sensible(self):
        # Model: 60%, fired at -110, placed at -125
        gap = edge_gap(-110, -125, 0.60)
        # Model EV/$1 ≈ +0.145, placed EV/$1 ≈ +0.080
        assert gap["ev_model_per_dollar"] == pytest.approx(0.1454, abs=0.001)
        assert gap["ev_placed_per_dollar"] == pytest.approx(0.080, abs=0.005)
        assert gap["ev_lost_frac"] > 0

    def test_zero_model_edge_returns_zero_retained(self):
        # Model exactly agrees with the book — no edge to start with
        p = implied_prob(-110)
        gap = edge_gap(-110, -120, p)
        assert gap["edge_retained_frac"] == 0.0
        assert gap["ev_lost_frac"] == 0.0


class TestKellyAtOdds:
    def test_no_edge_no_stake(self):
        # Model says 50% but odds imply 52.4% — negative edge → 0 stake
        result = kelly_stake_at_odds(0.50, -110, bankroll=1000)
        assert result["stake"] == 0.0
        assert result["full_kelly_frac"] == 0.0

    def test_strong_edge_produces_meaningful_stake(self):
        # 60% true on -110 line, $1000 bankroll
        result = kelly_stake_at_odds(0.60, -110, bankroll=1000)
        assert result["stake"] > 0
        # Capped at MAX_SINGLE_BET ($25 from config)
        assert result["stake"] <= 25.0

    def test_cap_kicks_in_for_huge_bankroll(self):
        # Big bankroll + clear edge → raw kelly > $25
        result = kelly_stake_at_odds(0.65, +150, bankroll=100_000)
        assert result["capped"] is True
        assert result["stake"] == 25.0

    def test_recompute_at_worse_odds_smaller_stake(self):
        a = kelly_stake_at_odds(0.60, -110, bankroll=1000)
        b = kelly_stake_at_odds(0.60, -125, bankroll=1000)
        # Worse line → smaller fractional Kelly → smaller stake
        assert b["fractional"] < a["fractional"]


class TestExplainPickMath:
    def test_basic_pick_renders(self):
        pick = {"side": "BOS ML", "odds": -110, "confidence": 60,
                "edge_pct": 0.076, "units": 2.0}
        out = explain_pick_math(pick)
        assert "BOS ML" in out
        assert "-110" in out
        assert "edge" in out.lower()
        assert "EV" in out

    def test_with_placed_odds_shows_gap(self):
        pick = {"side": "BOS ML", "odds": -110, "confidence": 60,
                "edge_pct": 0.076, "units": 2.0, "model_prob": 0.60}
        out = explain_pick_math(pick, placed_odds=-125, bankroll=1000)
        assert "-110" in out
        assert "-125" in out
        assert "Edge dropped" in out or "edge dropped" in out.lower()
        # Should include re-Kelly numbers
        assert "Kelly" in out

    def test_warns_when_edge_consumed(self):
        # Model only had 5% edge; placed at a line that wipes it out
        pick = {"side": "BOS ML", "odds": -110, "confidence": 55,
                "edge_pct": 0.05, "units": 1.0}
        out = explain_pick_math(pick, placed_odds=-150, bankroll=1000)
        assert "no longer +EV" in out or "fully consumed" in out


class TestParlay:
    def test_combine_two_pickem_legs(self):
        # +100 × +100 = decimal 4.0 → +300 American
        assert combine_parlay_odds([+100, +100]) == 300

    def test_combine_three_minus_legs(self):
        # Three -110s ≈ +595 American (decimal ≈ 6.95)
        result = combine_parlay_odds([-110, -110, -110])
        assert 580 <= result <= 610

    def test_empty_legs_returns_zero(self):
        assert combine_parlay_odds([]) == 0

    def test_parlay_ev_independent_legs(self):
        # Two coin-flip legs at +100 each → combined +300, breakeven 25%,
        # combined prob 25% → exactly breakeven (0 EV)
        ev = parlay_ev([0.5, 0.5], [+100, +100])
        assert ev["combined_prob"] == 0.25
        assert ev["combined_odds"] == 300
        assert ev["ev_per_dollar"] == pytest.approx(0, abs=0.001)
        assert ev["edge_pct"] == pytest.approx(0, abs=0.001)

    def test_parlay_ev_with_edge(self):
        # Three 60% legs at -110 each → strong +EV parlay
        ev = parlay_ev([0.6, 0.6, 0.6], [-110, -110, -110])
        assert ev["combined_prob"] == pytest.approx(0.216, abs=0.001)
        assert ev["edge_pct"] > 0

    def test_parlay_ev_mismatched_inputs(self):
        ev = parlay_ev([0.5, 0.5], [+100])  # length mismatch
        assert ev["combined_odds"] == 0
        assert ev["ev_per_dollar"] == 0.0
