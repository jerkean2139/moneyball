"""
Moneyball — Horse-racing handicapper.

A field-aware win-probability model in the same spirit as moneyball/model/
scorer.py for MLB. Inputs a list of horse dicts + a race context; outputs
a ranked field with model win probabilities and edge vs the morning line.

Factor weights are pulled from the consensus methodology of professional
handicappers (Beyer, Davidowitz, Quirin, Brisnet) — speed and class lead,
pace dynamics + form cycle + distance/surface fit fill in, post-position
bias and trainer/jockey stats are tiebreakers.

Nothing in this module hits the network or DB by default — pure functions
are the core. Persistence lives in horse_card.py.

Data shape — Horse:
    {
        "name":             "Vanguard",
        "post":             7,                  # 1-indexed
        "ml_odds":          550,                # +550 → 5/1 morning line, optional
        "jockey":           "I. Ortiz Jr.",
        "trainer":          "T. Pletcher",
        "running_style":    "P",                # E / P / S = early / presser / closer
        "speed_fig":        102,                # best-of-last-3 Beyer or composite
        "class_rating":     105,                # numeric, higher = tougher comp
        "last_3_finishes":  [3, 1, 2],          # 1=win, etc.
        "days_since":       21,                 # days since last race
        "distance_fit":     0.6,                # -1..+1
        "surface_fit":      0.5,                # -1..+1
        "trainer_win_pct":  0.20,
        "jockey_win_pct":   0.18,
        "equipment_change": "blinkers on",      # optional
        "lasix":            True,               # optional
    }

Data shape — RaceContext:
    {
        "track":          "Churchill Downs",
        "race_number":    12,
        "distance_furlongs": 10.0,              # 1.25 miles = 10f
        "surface":        "dirt",               # dirt / turf / synthetic
        "field_size":     20,
        "race_class":     "G1",
        "purse":          5_000_000,
        "off_at_local":   "2026-05-02T18:57",
    }
"""
from __future__ import annotations

import math
from typing import Iterable

# ── Weights ─────────────────────────────────────────────────────────────────
# Tuned to match consensus pro handicapper weight, with speed+class as the
# anchor (~50% combined) and pace dynamics + fit close behind.
WEIGHTS = {
    "speed":    0.25,
    "class":    0.20,
    "pace":     0.15,
    "form":     0.15,
    "fit":      0.10,
    "post":     0.07,
    "conx":     0.08,   # trainer + jockey combination
}
assert abs(sum(WEIGHTS.values()) - 1.0) < 0.01

SIGMOID_SCALE = 2.5
EDGE_OVERLAY_THRESHOLD = 0.05   # 5pp edge vs morning line = overlay flag

# Post-position bias by surface + field size. Each post gets a small
# additive (positive/negative) score. Numbers are rule-of-thumb based on
# multi-track studies; tune with your own track-specific data over time.
# Index 0 unused; posts are 1-indexed.
_POST_BIAS_DERBY_DIRT_20 = {  # 1.25 mi dirt, 20-horse Derby
    1: -0.40, 2: -0.30, 3: -0.10, 4:  0.00, 5:  0.10,
    6:  0.15, 7:  0.20, 8:  0.20, 9:  0.15, 10: 0.10,
    11: 0.05, 12: 0.05, 13: 0.00, 14: -0.05, 15: -0.10,
    16: -0.15, 17: -0.20, 18: -0.25, 19: -0.30, 20: -0.40,
}

_POST_BIAS_DIRT_2_TURN = {   # ~1 mile+ dirt, normal field
    1: -0.10, 2: -0.05, 3:  0.00, 4:  0.05, 5:  0.10,
    6:  0.10, 7:  0.05, 8:  0.00, 9: -0.05, 10: -0.10,
    11: -0.15, 12: -0.20, 13: -0.25, 14: -0.30,
}

_POST_BIAS_TURF_SHORT = {    # ≤1 mile turf — inside is gold
    1:  0.20, 2:  0.20, 3:  0.15, 4:  0.10, 5:  0.05,
    6:  0.00, 7: -0.05, 8: -0.10, 9: -0.15, 10: -0.20,
    11: -0.25, 12: -0.30, 13: -0.35, 14: -0.40,
}

# League averages for stat z-scoring. Update once per season.
LEAGUE_AVG = {
    "speed_fig":        90.0,
    "class_rating":     85.0,
    "trainer_win_pct":  0.13,
    "jockey_win_pct":   0.13,
}


# ── Helpers ─────────────────────────────────────────────────────────────────


def _z(value, mean, std):
    if value is None:
        return 0.0
    if std <= 0:
        return 0.0
    return (value - mean) / std


def _softmax(scores: list[float], temperature: float = 1.0) -> list[float]:
    """Convert raw scores to win probabilities (sums to 1.0)."""
    if not scores:
        return []
    # Numerical stability — subtract max
    max_s = max(scores)
    exps = [math.exp((s - max_s) / max(temperature, 1e-6)) for s in scores]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


def implied_prob_from_american(odds: int) -> float:
    """American odds → implied probability."""
    if odds == 0:
        return 0.5
    if odds < 0:
        return abs(odds) / (abs(odds) + 100)
    return 100 / (odds + 100)


# ── Per-factor functions ───────────────────────────────────────────────────


def speed_factor(horse: dict, field_speed_avg: float, field_speed_std: float) -> float:
    """Z-scored speed figure relative to the field. Capped to keep one
    blowout figure from dominating."""
    z = _z(horse.get("speed_fig"), field_speed_avg, field_speed_std)
    return max(-2.0, min(2.0, z))


def class_factor(horse: dict, field_class_avg: float, field_class_std: float) -> float:
    """Class rating z-score. Reflects how tough recent competition has been."""
    z = _z(horse.get("class_rating"), field_class_avg, field_class_std)
    return max(-2.0, min(2.0, z))


def form_factor(horse: dict) -> float:
    """Recent finish pattern + days-since.

    Returns something roughly in [-1, 1]:
      good cycle (W or top-3 last race): positive
      poor cycle (consistent off-the-board): negative
      penalty if returning from very long layoff (>180d) or very short (<6d)
    """
    finishes = horse.get("last_3_finishes") or []
    if not finishes:
        return 0.0
    # Most recent first weighting
    weights = [0.5, 0.3, 0.2]
    weighted = 0.0
    for i, f in enumerate(finishes[:3]):
        if not isinstance(f, int) or f <= 0:
            continue
        w = weights[i] if i < len(weights) else 0.0
        # 1st = +1, 2nd = +0.5, 3rd = +0.2, 4-6 = 0, 7+ = -0.5
        score = (
            1.0 if f == 1 else
            0.5 if f == 2 else
            0.2 if f == 3 else
            0.0 if f <= 6 else
            -0.5
        )
        weighted += w * score

    # Layoff penalty
    days = horse.get("days_since") or 0
    if days > 180:
        weighted -= 0.3
    elif days > 90:
        weighted -= 0.1
    elif 0 < days < 6:
        # Wheel-back without rest — slight negative
        weighted -= 0.1

    return max(-1.0, min(1.0, weighted))


def fit_factor(horse: dict) -> float:
    """Distance fit + surface fit, averaged."""
    d = horse.get("distance_fit", 0.0) or 0.0
    s = horse.get("surface_fit", 0.0) or 0.0
    return (d + s) / 2


def post_factor(horse: dict, race_context: dict) -> float:
    """Look up post-position bias for the surface/distance/field-size."""
    post = horse.get("post")
    if not post:
        return 0.0
    surface = (race_context.get("surface") or "dirt").lower()
    distance = race_context.get("distance_furlongs") or 8.0
    field_size = race_context.get("field_size") or 8

    if field_size >= 18 and surface == "dirt":
        bias = _POST_BIAS_DERBY_DIRT_20.get(post, -0.5)
    elif surface == "turf" and distance <= 8.0:
        bias = _POST_BIAS_TURF_SHORT.get(post, -0.4)
    else:
        bias = _POST_BIAS_DIRT_2_TURN.get(post, -0.4)
    return bias


def connections_factor(horse: dict) -> float:
    """Trainer + jockey combined z-score."""
    t_z = _z(horse.get("trainer_win_pct"), LEAGUE_AVG["trainer_win_pct"], 0.05)
    j_z = _z(horse.get("jockey_win_pct"),  LEAGUE_AVG["jockey_win_pct"],  0.05)
    return max(-1.5, min(1.5, (t_z + j_z) / 2))


# ── Pace dynamics ──────────────────────────────────────────────────────────


def analyze_pace(horses: list[dict]) -> dict:
    """Inspect the field's running styles. Returns a dict describing the
    pace scenario and a per-style adjustment.

    Lots of E (early-speed) horses → pace meltdown → closers benefit.
    Lone E with little pressure → wire-to-wire scenario, E benefits.
    Lots of S (closers) and few E → soft pace, E benefits even more.
    """
    style_counts = {"E": 0, "P": 0, "S": 0}
    for h in horses:
        s = (h.get("running_style") or "").upper()
        if s in style_counts:
            style_counts[s] += 1

    e, p, s = style_counts["E"], style_counts["P"], style_counts["S"]
    field_size = max(1, e + p + s)

    # Heuristic adjustments
    if e >= 4 or e / field_size >= 0.30:
        scenario = "pace_meltdown"
        adj = {"E": -0.3, "P": +0.05, "S": +0.30}
    elif e <= 1 and field_size >= 6:
        scenario = "soft_pace"
        adj = {"E": +0.40, "P": +0.10, "S": -0.20}
    else:
        scenario = "balanced"
        adj = {"E": +0.05, "P": +0.05, "S": -0.05}

    return {"scenario": scenario, "adjustments": adj, "counts": style_counts}


def pace_factor(horse: dict, pace: dict) -> float:
    """Apply the pace scenario's per-style adjustment to this horse."""
    style = (horse.get("running_style") or "").upper()
    return pace["adjustments"].get(style, 0.0)


# ── Field scoring ──────────────────────────────────────────────────────────


def _field_stats(horses: list[dict], key: str) -> tuple[float, float]:
    vals = [h.get(key) for h in horses if h.get(key) is not None]
    if not vals:
        return LEAGUE_AVG.get(key, 0), 1.0
    n = len(vals)
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / n
    std = math.sqrt(var) or 1.0
    return mean, std


def score_horse(horse: dict, race_context: dict, field_stats: dict,
                pace: dict) -> dict:
    """Produce the raw score + factor breakdown for a single horse."""
    sp = speed_factor(horse, field_stats["speed_mean"], field_stats["speed_std"])
    cl = class_factor(horse, field_stats["class_mean"], field_stats["class_std"])
    pa = pace_factor(horse, pace)
    fr = form_factor(horse)
    ft = fit_factor(horse)
    po = post_factor(horse, race_context)
    cx = connections_factor(horse)

    raw = (
        WEIGHTS["speed"] * sp +
        WEIGHTS["class"] * cl +
        WEIGHTS["pace"]  * pa +
        WEIGHTS["form"]  * fr +
        WEIGHTS["fit"]   * ft +
        WEIGHTS["post"]  * po +
        WEIGHTS["conx"]  * cx
    )

    return {
        "raw_score": raw,
        "factors": {
            "speed": round(sp, 3),
            "class": round(cl, 3),
            "pace":  round(pa, 3),
            "form":  round(fr, 3),
            "fit":   round(ft, 3),
            "post":  round(po, 3),
            "conx":  round(cx, 3),
        },
    }


def score_field(horses: list[dict], race_context: dict,
                temperature: float = 0.6) -> list[dict]:
    """Score every horse in the field. Returns a list sorted by win prob desc.

    Each entry has:
        name, post, ml_odds, win_prob, raw_score, factors,
        edge_pct (vs ml_odds, if provided),
        is_overlay (edge >= EDGE_OVERLAY_THRESHOLD),
        fair_odds (american)
    """
    if not horses:
        return []

    # Field-level stats for z-scoring
    sp_mean, sp_std = _field_stats(horses, "speed_fig")
    cl_mean, cl_std = _field_stats(horses, "class_rating")
    field_stats = {
        "speed_mean": sp_mean, "speed_std": sp_std,
        "class_mean": cl_mean, "class_std": cl_std,
    }

    pace = analyze_pace(horses)

    scored = []
    for h in horses:
        s = score_horse(h, race_context, field_stats, pace)
        scored.append({**s, "horse": h})

    raw_scores = [s["raw_score"] for s in scored]
    probs = _softmax(raw_scores, temperature=temperature)

    out = []
    for s, p in zip(scored, probs):
        h = s["horse"]
        entry = {
            "name":      h.get("name"),
            "post":      h.get("post"),
            "jockey":    h.get("jockey"),
            "trainer":   h.get("trainer"),
            "ml_odds":   h.get("ml_odds"),
            "win_prob":  round(p, 4),
            "raw_score": round(s["raw_score"], 4),
            "factors":   s["factors"],
        }
        # Compute edge + overlay flag if the morning line is provided
        ml = h.get("ml_odds")
        if ml is not None:
            implied = implied_prob_from_american(ml)
            edge = p - implied
            entry["implied_prob"] = round(implied, 4)
            entry["edge_pct"]     = round(edge, 4)
            entry["is_overlay"]   = edge >= EDGE_OVERLAY_THRESHOLD
        # Fair odds for any prob
        if 0 < p < 1:
            if p >= 0.5:
                entry["fair_odds"] = -int(round(p / (1 - p) * 100))
            else:
                entry["fair_odds"] = int(round((1 - p) / p * 100))
        out.append(entry)

    out.sort(key=lambda e: -e["win_prob"])
    return out


# ── Output formatting ──────────────────────────────────────────────────────


def value_picks(scored_field: list[dict], top_n: int = 3) -> list[dict]:
    """Return the top N value bets (positive edge, sorted by edge desc)."""
    overlays = [e for e in scored_field if e.get("is_overlay")]
    overlays.sort(key=lambda e: -e.get("edge_pct", 0))
    return overlays[:top_n]


def format_card(scored_field: list[dict], race_context: dict) -> str:
    """Plain-text summary suitable for a Telegram <pre> block."""
    if not scored_field:
        return "No horses to score."

    lines = []
    track = race_context.get("track", "?")
    rn = race_context.get("race_number", "?")
    dist = race_context.get("distance_furlongs", "?")
    surf = race_context.get("surface", "?")
    lines.append(f"🐎 {track}  Race {rn}  ·  {dist}f {surf}")
    lines.append("")
    lines.append(f"{'#':>2}  {'Horse':<22} {'Win%':>5}  {'ML':>5}  {'Fair':>5}  {'Edge':>6}")
    lines.append("─" * 56)
    for entry in scored_field:
        name = (entry["name"] or "?")[:22]
        win = f"{entry['win_prob'] * 100:.1f}%"
        ml = entry.get("ml_odds")
        ml_s = f"{ml:+d}" if ml is not None else "  —"
        fair = entry.get("fair_odds")
        fair_s = f"{fair:+d}" if fair is not None else "  —"
        edge = entry.get("edge_pct")
        edge_s = (f"{edge * 100:+.1f}pp" if edge is not None else "    —")
        flag = " ★" if entry.get("is_overlay") else ""
        lines.append(
            f"{entry['post']:>2}  {name:<22} {win:>5}  {ml_s:>5}  {fair_s:>5}  {edge_s:>6}{flag}"
        )

    overlays = value_picks(scored_field)
    if overlays:
        lines.append("")
        lines.append("VALUE PLAYS (★) — model probability beats morning line by ≥5pp")
        for o in overlays:
            lines.append(
                f"  #{o['post']} {o['name']}  "
                f"model {o['win_prob'] * 100:.1f}% vs ML {o['ml_odds']:+d} "
                f"(implied {o['implied_prob'] * 100:.1f}%) — "
                f"edge +{o['edge_pct'] * 100:.1f}pp"
            )

    return "\n".join(lines)
