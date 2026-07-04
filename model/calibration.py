"""Closed-loop probability calibration via temperature scaling.

Pulls settled ML / F5 ML picks joined with their stored model predictions,
fits a single scalar temperature T that minimizes log loss on
sigmoid(logit(p) / T), and caches it. score_game() applies the cached T to
its raw probabilities before computing edge and confidence.

T > 1 → model is overconfident, predictions get pulled toward 0.5
T < 1 → model is underconfident, predictions get pushed away from 0.5
T = 1 → no adjustment

Recomputed automatically by run_settle.py after each day's results land.
"""
import os
import sys
import json
import math
import sqlite3
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import DB_PATH

CALIBRATION_PATH = "/tmp/moneyball_calibration.json"
# 100+ samples needed before fitting a temperature parameter. At n=20 the
# 95% CI on T is roughly ±0.4, which means daily oscillation between 0.8 and
# 1.6 fitting noise rather than calibration. n=100 gives ±0.15 and n=200 ±0.10.
MIN_SAMPLES = 100
DEFAULT_T = 1.0
# Search T in [0.50, 3.00] in 0.05 steps. Wide enough to catch heavy
# overconfidence; the lower bound is well below the realistic regime.
T_GRID = [0.5 + 0.05 * i for i in range(51)]


# ── persistence ──────────────────────────────────────────────────────────────

def _load() -> dict:
    if not os.path.exists(CALIBRATION_PATH):
        return {"temperature": DEFAULT_T, "n_samples": 0, "log_loss": None}
    try:
        with open(CALIBRATION_PATH) as f:
            return json.load(f)
    except Exception:
        return {"temperature": DEFAULT_T, "n_samples": 0, "log_loss": None}


def _save(state: dict) -> None:
    state = {**state, "updated_at": datetime.now(timezone.utc).isoformat()}
    try:
        with open(CALIBRATION_PATH, "w") as f:
            json.dump(state, f)
    except Exception as exc:
        print(f"[calibration] save failed: {exc}")


_cache: dict | None = None


# ── math ─────────────────────────────────────────────────────────────────────

def _logit(p: float) -> float:
    p = min(0.9999, max(0.0001, p))
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _log_loss(samples: list) -> float:
    n = len(samples)
    if n == 0:
        return 0.0
    s = 0.0
    for p, y in samples:
        p = min(0.9999, max(0.0001, p))
        s += -(y * math.log(p) + (1 - y) * math.log(1 - p))
    return s / n


# ── data ─────────────────────────────────────────────────────────────────────

def _fetch_settled(min_samples: int = MIN_SAMPLES) -> list:
    """Settled ML / F5_ML picks joined with the stored prediction.

    For each settled pick, we look up the **probability assigned to the side
    we actually bet** (not just `max(home, away)`). This matters when the
    model picks a 52% home favorite that loses — the calibrator should see
    a 0.52 prob with y=0, not be confused about which side was predicted.

    Returns a list of (prob_for_picked_side, won_int) tuples, with f5_ml
    rows joined to predictions for now (future: separate f5 prediction table
    if F5 turns out to need its own T).
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        # Need to know whether the bet was home or away. Side is stored as
        # "{TEAM_ABBR} ML" or "{TEAM_ABBR} F5 ML"; we resolve via teams.
        rows = conn.execute(
            """SELECT p.result, p.side, pr.home_win_prob, pr.away_win_prob,
                      ht.abbreviation AS home_abbr,
                      at.abbreviation AS away_abbr
               FROM picks p
               JOIN predictions pr
                 ON pr.game_id = p.game_id AND pr.game_date = p.game_date
               JOIN games g       ON g.game_id  = p.game_id
               JOIN teams ht      ON ht.team_id = g.home_team_id
               JOIN teams at      ON at.team_id = g.away_team_id
               WHERE p.result IN ('won', 'lost')
                 AND p.bet_type IN ('moneyline', 'f5_ml')
                 AND pr.home_win_prob IS NOT NULL
                 AND pr.away_win_prob IS NOT NULL"""
        ).fetchall()
    finally:
        conn.close()

    samples = []
    for r in rows:
        side = (r["side"] or "").split()[0]  # "NYY ML" → "NYY"
        if side == r["home_abbr"]:
            prob = r["home_win_prob"]
        elif side == r["away_abbr"]:
            prob = r["away_win_prob"]
        else:
            # Side abbreviation didn't match either team — skip rather than
            # silently use max(); something is wrong with the row.
            continue
        won = 1 if r["result"] == "won" else 0
        samples.append((prob, won))
    return samples


# ── public API ───────────────────────────────────────────────────────────────

def compute_temperature(min_samples: int = MIN_SAMPLES, verbose: bool = False) -> dict:
    """Re-fit the temperature parameter and persist it. Returns the new state."""
    samples = _fetch_settled(min_samples)

    if len(samples) < min_samples:
        state = {
            "temperature": DEFAULT_T,
            "n_samples": len(samples),
            "log_loss": None,
            "reason": f"insufficient samples ({len(samples)} < {min_samples})",
        }
        _save(state)
        global _cache
        _cache = state
        if verbose:
            print(f"[calibration] keeping T=1.0 — only {len(samples)} settled ML picks")
        return state

    raw_loss = _log_loss(samples)

    best_T = DEFAULT_T
    best_loss = float("inf")
    for T in T_GRID:
        scaled = [(_sigmoid(_logit(p) / T), y) for p, y in samples]
        loss = _log_loss(scaled)
        if loss < best_loss:
            best_loss = loss
            best_T = T

    state = {
        "temperature": round(best_T, 2),
        "n_samples": len(samples),
        "log_loss": round(best_loss, 4),
        "raw_log_loss": round(raw_loss, 4),
    }
    _save(state)
    _cache = state
    if verbose:
        delta = raw_loss - best_loss
        print(
            f"[calibration] T={best_T:.2f} on {len(samples)} samples "
            f"(log loss {best_loss:.4f} vs raw {raw_loss:.4f}, Δ={delta:+.4f})"
        )
    return state


def apply_calibration(prob: float) -> float:
    """Apply the cached temperature scaling to a raw probability.

    Returns prob unchanged when T == 1.0 (default / not yet calibrated)
    so the call is free for callers who haven't accumulated enough data.
    """
    global _cache
    if _cache is None:
        _cache = _load()
    T = _cache.get("temperature", DEFAULT_T) or DEFAULT_T
    if T == 1.0 or T <= 0:
        return prob
    return _sigmoid(_logit(prob) / T)


def reload_calibration() -> dict:
    """Force re-read of the calibration file (e.g. after settlement updates it
    in a separate process)."""
    global _cache
    _cache = _load()
    return _cache


def current_state() -> dict:
    """Inspect the current calibration without mutating cache."""
    return _load()


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Moneyball calibration")
    parser.add_argument("--recompute", action="store_true",
                        help="Re-fit temperature from settled picks and save")
    parser.add_argument("--min-samples", type=int, default=MIN_SAMPLES,
                        help="Minimum settled picks required to fit (default: 20)")
    args = parser.parse_args()

    if args.recompute:
        s = compute_temperature(min_samples=args.min_samples, verbose=True)
    else:
        s = current_state()
    print(json.dumps(s, indent=2))
