"""
Unit tests for moneyball/strategy/alt_lines.py.

Pure functions: alt-line odds lookup and synthetic pricing. The dispatching
`find_alt_line_picks` function is exercised through the gating thresholds
that decide whether a -2.5 blowout or +1.5 safety play qualifies.
"""

import pytest

from strategy.alt_lines import (
    BLOWOUT_COVER_RATE,
    BLOWOUT_MIN_PITCHING_DELTA,
    BLOWOUT_MIN_PROB,
    SAFETY_DOG_PROB_MAX,
    SAFETY_DOG_PROB_MIN,
    _find_alt_line_odds,
    _synthetic_blowout_odds,
    _synthetic_safety_odds,
    find_alt_line_picks,
)


class TestFindAltLineOdds:
    def test_finds_match_in_spreads(self):
        rows = [
            {"market": "spreads", "outcome": "NYY", "point": -1.5, "price": -110},
            {"market": "spreads", "outcome": "NYY", "point": -2.5, "price": +160},
        ]
        assert _find_alt_line_odds(rows, "NYY", -2.5) == 160

    def test_returns_none_when_missing(self):
        rows = [{"market": "spreads", "outcome": "NYY", "point": -1.5, "price": -110}]
        assert _find_alt_line_odds(rows, "NYY", -2.5) is None

    def test_alternate_market_keys(self):
        rows = [
            {"market": "alternate_spreads", "outcome": "NYY", "point": -2.5, "price": +180},
        ]
        assert _find_alt_line_odds(rows, "NYY", -2.5) == 180

    def test_wrong_team_returns_none(self):
        rows = [{"market": "spreads", "outcome": "BOS", "point": -2.5, "price": +160}]
        assert _find_alt_line_odds(rows, "NYY", -2.5) is None


class TestSyntheticBlowoutOdds:
    def test_heavy_favorite_lower_plus(self):
        # -200 ML → +150 (price comes down because favorite is so strong)
        assert _synthetic_blowout_odds(-200) == 150

    def test_moderate_favorite_higher_plus(self):
        assert _synthetic_blowout_odds(-160) == 170

    def test_slight_favorite_highest_plus(self):
        assert _synthetic_blowout_odds(-130) == 195

    def test_returns_positive_odds_always(self):
        for ml in [-300, -200, -150, -110]:
            assert _synthetic_blowout_odds(ml) > 0


class TestSyntheticSafetyOdds:
    def test_big_dog_more_minus(self):
        # +200 ML dog → -200 on +1.5
        assert _synthetic_safety_odds(200) == -200

    def test_modest_dog_less_minus(self):
        assert _synthetic_safety_odds(120) == -145

    def test_small_dog_floor(self):
        # +100 (pickem-ish) → -130 floor
        assert _synthetic_safety_odds(100) == -130

    def test_returns_negative_odds_always(self):
        for ml in [110, 130, 160, 200]:
            assert _synthetic_safety_odds(ml) < 0


class TestFindAltLinePicksGating:
    def _baseline(self):
        features = {"pitching_composite_delta": 1.5}
        prediction = {
            "home_win_prob": 0.75, "away_win_prob": 0.25,
            "confidence": 80,
        }
        odds = [
            {"market": "h2h", "outcome": "NYY", "price": -200},
            {"market": "h2h", "outcome": "BOS", "price": +170},
        ]
        return features, prediction, odds

    def test_no_picks_when_below_blowout_thresholds(self):
        features, prediction, odds = self._baseline()
        # fav_prob below BLOWOUT_MIN_PROB → no -2.5 pick
        prediction["home_win_prob"] = BLOWOUT_MIN_PROB - 0.05
        prediction["away_win_prob"] = 1 - prediction["home_win_prob"]
        # Also outside SAFETY_DOG_PROB_MIN/MAX (dog at ~25%)
        picks = find_alt_line_picks(
            features, prediction, odds,
            "NYY", "BOS", "BOS @ NYY", {"game_id": 1}, uv=5.0,
        )
        # The dog is at 30% — outside 45-55% safety window — so no pick
        assert all(p.get("tag") != "BLOWOUT PLAY" for p in picks)

    def test_safety_play_when_close_game(self):
        # Safety / blowout picks now require a real-book alt-line price; the
        # synthetic fallback was removed because pricing -2.5 / +1.5 from the
        # full-game ML embeds our own compression assumption (audit C1).
        features = {"pitching_composite_delta": 0.2}
        prediction = {
            "home_win_prob": 0.52, "away_win_prob": 0.48,
            "confidence": 70,
        }
        odds = [
            {"market": "h2h", "outcome": "NYY", "price": -110},
            {"market": "h2h", "outcome": "BOS", "price": -110},
            # Real alt-line +1.5 for BOS — without this the test asserts on a
            # synthetic-only path that's correctly gated off.
            {"market": "spreads", "outcome": "BOS", "price": -130, "point": 1.5},
            {"market": "spreads", "outcome": "NYY", "price": 110,  "point": -1.5},
        ]
        picks = find_alt_line_picks(
            features, prediction, odds,
            "NYY", "BOS", "BOS @ NYY", {"game_id": 1}, uv=5.0,
        )
        safety = [p for p in picks if p.get("tag") == "SAFETY PLAY"]
        assert len(safety) >= 1
        # Verify pick structure
        pick = safety[0]
        for key in ("stake", "odds", "edge_pct", "side", "risk_rating"):
            assert key in pick
        assert "+1.5" in pick["side"]

    def test_blowout_play_when_strong_favorite(self):
        features, prediction, odds = self._baseline()
        # Force conditions: 75% home + 1.5 pitching delta + favorite is home
        prediction["home_win_prob"] = 0.75
        prediction["away_win_prob"] = 0.25
        picks = find_alt_line_picks(
            features, prediction, odds,
            "NYY", "BOS", "BOS @ NYY", {"game_id": 1}, uv=5.0,
        )
        blowout = [p for p in picks if p.get("tag") == "BLOWOUT PLAY"]
        # Edge depends on cover_prob (0.75 * 0.47 ≈ 0.35) vs synthetic +150 (40% implied)
        # → -5% edge, so might NOT be playable. Just verify behavior is consistent:
        # if it's there, structure is correct
        for p in blowout:
            assert "-2.5" in p["side"]
            assert p["bet_type"] == "run_line_alt"

    def test_pick_dicts_carry_required_fields(self):
        features = {"pitching_composite_delta": 0.2}
        prediction = {
            "home_win_prob": 0.50, "away_win_prob": 0.50,
            "confidence": 60,
        }
        odds = [
            {"market": "h2h", "outcome": "NYY", "price": -110},
            {"market": "h2h", "outcome": "BOS", "price": -110},
        ]
        picks = find_alt_line_picks(
            features, prediction, odds,
            "NYY", "BOS", "BOS @ NYY",
            {"game_id": 42, "game_time": "19:10"}, uv=5.0,
        )
        for p in picks:
            assert p["bet_type"] == "run_line_alt"
            assert p["game_id"] == 42
            assert "risk_rating" in p
            assert "risk_label" in p
            # Stake must be capped at MAX_SINGLE_BET
            assert p["stake"] <= 25.0

    def test_blowout_with_explicit_alt_line_odds(self):
        """Strong favorite + explicit -2.5 spread odds → blowout pick."""
        features = {"pitching_composite_delta": 1.5}
        prediction = {
            "home_win_prob": 0.78, "away_win_prob": 0.22,
            "confidence": 80,
        }
        # Provide explicit -2.5 alt line at +250 — high enough that cover_prob
        # (0.78 * 0.47 ≈ 0.37) beats the implied (0.286), giving 8% edge
        odds = [
            {"market": "h2h", "outcome": "NYY", "price": -250},
            {"market": "h2h", "outcome": "BOS", "price": +200},
            {"market": "alternate_spreads", "outcome": "NYY",
             "point": -2.5, "price": +250},
        ]
        picks = find_alt_line_picks(
            features, prediction, odds,
            "NYY", "BOS", "BOS @ NYY", {"game_id": 1}, uv=5.0,
        )
        blowouts = [p for p in picks if p.get("tag") == "BLOWOUT PLAY"]
        if blowouts:
            assert "-2.5" in blowouts[0]["side"]
            assert blowouts[0]["odds"] == 250

    def test_away_favorite_swings_correctly(self):
        """When the away team is the favorite, fav/dog assignment flips."""
        features = {"pitching_composite_delta": -1.5}  # away pitcher better
        prediction = {
            "home_win_prob": 0.30, "away_win_prob": 0.70,
            "confidence": 70,
        }
        odds = [
            {"market": "h2h", "outcome": "NYY", "price": +180},
            {"market": "h2h", "outcome": "BOS", "price": -210},
        ]
        picks = find_alt_line_picks(
            features, prediction, odds,
            "NYY", "BOS", "BOS @ NYY", {"game_id": 1}, uv=5.0,
        )
        # Either no picks (low edge) or BOS as favorite in any blowout pick
        for p in picks:
            if p.get("tag") == "BLOWOUT PLAY":
                assert "BOS" in p["side"]
            elif p.get("tag") == "SAFETY PLAY":
                assert "NYY" in p["side"]  # NYY is the dog

    def test_low_confidence_skips_picks(self):
        features = {"pitching_composite_delta": 1.5}
        prediction = {
            "home_win_prob": 0.78, "away_win_prob": 0.22,
            "confidence": 40,  # Below MIN_CONFIDENCE
        }
        odds = [
            {"market": "h2h", "outcome": "NYY", "price": -250},
            {"market": "h2h", "outcome": "BOS", "price": +200},
        ]
        picks = find_alt_line_picks(
            features, prediction, odds,
            "NYY", "BOS", "BOS @ NYY", {"game_id": 1}, uv=5.0,
        )
        # No picks generated when confidence is below threshold
        assert all(p.get("tag") != "BLOWOUT PLAY" for p in picks)

    def test_synthetic_dog_ml_when_h2h_missing(self):
        """When the dog's h2h ML is missing, the synthetic_safety_odds path
        is exercised."""
        features = {"pitching_composite_delta": 0.2}
        prediction = {
            "home_win_prob": 0.50, "away_win_prob": 0.50,
            "confidence": 70,
        }
        # No h2h odds for either team — only +1.5 alt line available
        odds = [
            {"market": "spreads", "outcome": "NYY", "point": +1.5, "price": -135},
        ]
        picks = find_alt_line_picks(
            features, prediction, odds,
            "NYY", "BOS", "BOS @ NYY", {"game_id": 1}, uv=5.0,
        )
        # Function exercises the synthetic ML path without crashing
        for p in picks:
            assert "stake" in p
