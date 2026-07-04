"""
Moneyball — pick math helpers for chat-based analysis.

Pure functions used by chat.py to explain pick math, compare model odds vs
placed odds (e.g. when MGM gives you a worse line than the model fired at),
and recompute Kelly sizing at the worse line.

Nothing in this module hits a DB or the network — it's all arithmetic,
which makes it trivial to unit test and safe to call inside an LLM
context-building loop on every chat turn.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from config import KELLY_FRACTION, MAX_SINGLE_BET


# ── Odds conversions ─────────────────────────────────────────────────────────


def implied_prob(american_odds: int) -> float:
    """American odds → implied probability (0-1)."""
    if american_odds == 0:
        return 0.5
    if american_odds < 0:
        return abs(american_odds) / (abs(american_odds) + 100)
    return 100 / (american_odds + 100)


def fair_american_odds(true_prob: float) -> int:
    """Probability → fair American odds (no vig). Useful for showing what
    the line *should* be vs what the book is offering."""
    if true_prob <= 0 or true_prob >= 1:
        raise ValueError("probability must be between 0 and 1 exclusive")
    if true_prob >= 0.5:
        return -int(round(true_prob / (1 - true_prob) * 100))
    return int(round((1 - true_prob) / true_prob * 100))


def payout_per_dollar(american_odds: int) -> float:
    """Return the profit per $1 staked at these odds (excludes the stake itself).

    -110 → 0.909 (you risk $1 to win $0.91)
    +150 → 1.50  (you risk $1 to win $1.50)
    """
    if american_odds == 0:
        return 0.0
    if american_odds < 0:
        return 100 / abs(american_odds)
    return american_odds / 100


def ev_per_dollar(true_prob: float, american_odds: int) -> float:
    """Expected value per $1 staked at the given odds, given true probability."""
    b = payout_per_dollar(american_odds)
    return true_prob * b - (1 - true_prob)


# ── Edge calc ────────────────────────────────────────────────────────────────


def edge_pct(model_prob: float, american_odds: int) -> float:
    """Decimal edge: model_prob - implied_prob. 0.05 = 5%."""
    return model_prob - implied_prob(american_odds)


def edge_gap(model_odds: int, placed_odds: int, model_prob: float) -> dict:
    """
    Compare a pick's edge at the model's original odds vs the user's
    actually-placed odds (e.g. what MGM gave you).

    Returns a dict with:
      model_edge_pct       — edge at the model's odds
      placed_edge_pct      — edge at the placed odds
      edge_lost_pct        — points of edge given up by taking the worse line
      edge_retained_frac   — fraction of original edge that survives
      ev_model_per_dollar  — EV per $1 at model odds
      ev_placed_per_dollar — EV per $1 at placed odds
      ev_lost_frac         — fraction of model EV given up at placed odds
                              (1.0 means the worse line ate ALL the edge)
      still_playable       — placed_edge_pct >= MIN_EDGE_PCT (still +EV)
    """
    from config import MIN_EDGE_PCT

    me = edge_pct(model_prob, model_odds)
    pe = edge_pct(model_prob, placed_odds)
    lost = me - pe
    # 1e-9 tolerance keeps floating-point noise (where me is technically
    # 1e-16 but the user thinks of it as zero edge) from blowing up the
    # division below.
    retained = pe / me if me > 1e-9 else 0.0

    ev_m = ev_per_dollar(model_prob, model_odds)
    ev_p = ev_per_dollar(model_prob, placed_odds)
    ev_lost_frac = (ev_m - ev_p) / ev_m if ev_m > 1e-9 else 0.0

    return {
        "model_edge_pct":       round(me, 4),
        "placed_edge_pct":      round(pe, 4),
        "edge_lost_pct":        round(lost, 4),
        "edge_retained_frac":   round(retained, 3),
        "ev_model_per_dollar":  round(ev_m, 4),
        "ev_placed_per_dollar": round(ev_p, 4),
        "ev_lost_frac":         round(ev_lost_frac, 3),
        "still_playable":       pe >= MIN_EDGE_PCT,
    }


# ── Kelly sizing ─────────────────────────────────────────────────────────────


def kelly_stake_at_odds(true_prob: float, american_odds: int,
                        bankroll: float, kelly_fraction: float = KELLY_FRACTION,
                        max_single_bet: float = MAX_SINGLE_BET) -> dict:
    """
    Recompute Kelly stake at the given odds.

    Returns:
      full_kelly_frac   — full-Kelly fraction of bankroll (0-1; 0 means no edge)
      fractional        — full_kelly × kelly_fraction
      stake             — fractional × bankroll, capped at max_single_bet
      capped            — True if the cap kicked in
    """
    b = payout_per_dollar(american_odds)
    if b <= 0:
        return {"full_kelly_frac": 0.0, "fractional": 0.0,
                "stake": 0.0, "capped": False}
    p = true_prob
    q = 1 - p
    full_kelly = (b * p - q) / b
    if full_kelly <= 0:
        return {"full_kelly_frac": 0.0, "fractional": 0.0,
                "stake": 0.0, "capped": False}

    fractional = full_kelly * kelly_fraction
    raw = fractional * bankroll
    capped = raw > max_single_bet
    stake = min(raw, max_single_bet)
    return {
        "full_kelly_frac": round(full_kelly, 4),
        "fractional":      round(fractional, 4),
        "stake":           round(stake, 2),
        "capped":          capped,
    }


# ── Pick explanation ─────────────────────────────────────────────────────────


def explain_pick_math(pick: dict, placed_odds: int | None = None,
                      bankroll: float | None = None) -> str:
    """
    Produce a plain-English math breakdown for a pick. Designed to be
    droppable into a chat reply. Optional `placed_odds` triggers the
    odds-gap analysis (model fired at X, you got Y — here's the impact).
    """
    side       = pick.get("side", "?")
    model_odds = int(pick.get("odds", 0))
    confidence = pick.get("confidence", 0)
    units      = pick.get("units", 0)
    pre_edge   = pick.get("edge_pct", 0)  # may be None

    # If the pick already carries a model_prob (some flows do), use it; else
    # back it out from confidence + edge.
    model_prob = pick.get("model_prob")
    if model_prob is None and pre_edge is not None:
        # Model edge was edge_pct = model_prob - implied(model_odds), so:
        try:
            model_prob = implied_prob(model_odds) + float(pre_edge)
        except Exception:
            model_prob = None
    if model_prob is None and confidence:
        # Last resort: treat confidence as a (less precise) proxy
        model_prob = confidence / 100

    lines = [
        f"📐 <b>{side}</b>  ({model_odds:+d})",
    ]

    if model_prob is not None:
        impl = implied_prob(model_odds) * 100
        true_p = model_prob * 100
        edge = edge_pct(model_prob, model_odds) * 100
        ev = ev_per_dollar(model_prob, model_odds) * 100
        fair = fair_american_odds(model_prob)
        lines.append(
            f"  Model says: {true_p:.1f}% true · book implies {impl:.1f}% · "
            f"<b>edge {edge:+.1f}pp</b> · fair price {fair:+d}"
        )
        lines.append(f"  EV at model odds: <b>{ev:+.1f}¢ per $1</b> staked")

    if units:
        lines.append(f"  Model unit choice: <b>{units}u</b>  (≈ {confidence}% confidence)")

    # Odds-gap if user actually placed the bet at a worse line
    if placed_odds is not None and model_prob is not None:
        gap = edge_gap(model_odds, int(placed_odds), model_prob)
        ev_gap = (gap["ev_model_per_dollar"] - gap["ev_placed_per_dollar"]) * 100
        lines.append("")
        lines.append(
            f"📍 You placed at <b>{int(placed_odds):+d}</b>  "
            f"(model fired at {model_odds:+d}):"
        )
        lines.append(
            f"  Edge dropped from <b>{gap['model_edge_pct']*100:+.1f}pp</b> "
            f"to <b>{gap['placed_edge_pct']*100:+.1f}pp</b>  "
            f"({gap['edge_retained_frac']*100:.0f}% of model edge retained)"
        )
        lines.append(
            f"  EV per $1: <b>{gap['ev_model_per_dollar']*100:+.1f}¢</b> → "
            f"<b>{gap['ev_placed_per_dollar']*100:+.1f}¢</b>  "
            f"(gave up {ev_gap:.1f}¢ to the worse line)"
        )
        if not gap["still_playable"]:
            lines.append(
                "  ⚠️ <b>At your line the bet is no longer +EV</b> — model edge fully consumed."
            )
        elif gap["edge_retained_frac"] < 0.5:
            lines.append(
                "  ⚠️ Less than half the edge survived. Consider passing or reducing size."
            )

        if bankroll:
            kelly_at_placed = kelly_stake_at_odds(
                model_prob, int(placed_odds), bankroll)
            kelly_at_model = kelly_stake_at_odds(
                model_prob, model_odds, bankroll)
            lines.append(
                f"  Kelly stake on ${bankroll:.0f} bankroll: "
                f"${kelly_at_model['stake']:.2f} (model) → "
                f"${kelly_at_placed['stake']:.2f} (placed)"
            )

    return "\n".join(lines)


# ── Parlay math ─────────────────────────────────────────────────────────────


def combine_parlay_odds(legs: list[int]) -> int:
    """Combine N American moneylines into a single American payout.

    Decimal multiplication then back-convert to American.
    Returns 0 if any leg is invalid.
    """
    if not legs:
        return 0
    decimal = 1.0
    for o in legs:
        decimal *= payout_per_dollar(o) + 1.0
    profit = decimal - 1.0  # decimal includes the stake
    if profit <= 0:
        return 0
    if profit >= 1:
        return int(round(profit * 100))
    return -int(round(100 / profit))


def parlay_ev(leg_probs: list[float], leg_odds: list[int]) -> dict:
    """EV analysis of a multi-leg parlay assuming legs are independent.

    Returns:
      combined_prob       — product of leg probs
      combined_odds       — combined American payout
      ev_per_dollar       — EV per $1 staked
      breakeven_prob      — implied prob from combined_odds
      edge_pct            — combined_prob - breakeven_prob
    """
    if len(leg_probs) != len(leg_odds) or not leg_probs:
        return {"combined_prob": 0.0, "combined_odds": 0,
                "ev_per_dollar": 0.0, "breakeven_prob": 0.0, "edge_pct": 0.0}
    prob = 1.0
    for p in leg_probs:
        prob *= p
    odds = combine_parlay_odds(leg_odds)
    impl = implied_prob(odds)
    ev = ev_per_dollar(prob, odds)
    return {
        "combined_prob":  round(prob, 4),
        "combined_odds":  odds,
        "ev_per_dollar":  round(ev, 4),
        "breakeven_prob": round(impl, 4),
        "edge_pct":       round(prob - impl, 4),
    }
