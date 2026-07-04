import sqlite3
import sys, os
from datetime import date
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import DB_PATH, MAX_DAILY_EXPOSURE_PCT, MAX_SINGLE_BET, MAX_PICKS_PER_DAY, MAX_PARLAYS_PER_DAY, unit_value, INITIAL_BANKROLL

def get_current_bankroll() -> float:
    """Return the starting balance for today's pipeline run.

    Reads the most recent PRIOR day's ending_balance so that re-running the
    daily pipeline on the same day doesn't compound the staking deduction.
    """
    today = date.today().isoformat()
    conn = sqlite3.connect(DB_PATH)
    # Use today's locked-in starting_balance if the pipeline already ran today
    today_row = conn.execute(
        "SELECT starting_balance FROM bankroll WHERE date = ?", (today,)
    ).fetchone()
    if today_row:
        conn.close()
        return today_row[0]
    # First run today — use previous day's ending
    row = conn.execute(
        "SELECT ending_balance FROM bankroll WHERE date < ? ORDER BY date DESC LIMIT 1",
        (today,)
    ).fetchone()
    conn.close()
    return row[0] if row else INITIAL_BANKROLL

def get_daily_limits(bankroll: float) -> dict:
    return {
        "max_total_stake": round(bankroll * MAX_DAILY_EXPOSURE_PCT, 2),
        "max_single_stake": MAX_SINGLE_BET,
        "unit_value": unit_value(bankroll),
        "max_picks": MAX_PICKS_PER_DAY,
        "max_parlays": MAX_PARLAYS_PER_DAY,
    }

def enforce_limits(picks: list, limits: dict) -> list:
    """Trim picks to fit within daily limits. Best picks survive."""
    # Sort: lower risk first, then higher edge
    ranked = sorted(picks, key=lambda p: (p.get("risk_rating", 3), -p.get("edge_pct", 0)))

    approved = []
    total_staked = 0.0
    parlays = 0

    for pick in ranked:
        if pick["bet_type"] == "parlay":
            if parlays >= limits["max_parlays"]:
                continue
            parlays += 1

        if len(approved) >= limits["max_picks"] + limits["max_parlays"]:
            break

        if total_staked + pick["stake"] > limits["max_total_stake"]:
            continue

        if pick["stake"] > limits["max_single_stake"]:
            pick["stake"] = limits["max_single_stake"]

        total_staked += pick["stake"]
        approved.append(pick)

    return approved

def record_daily(today: str, picks: list, bankroll: float, mode: str = "paper"):
    """Record today's betting activity.

    On first call for the day: INSERT a fresh row with today's starting_balance.
    On subsequent calls (pipeline re-run): UPDATE stakes/picks only — never
    overwrite starting_balance so the bankroll stays consistent across re-runs.
    """
    total_staked = sum(p["stake"] for p in picks)
    ending_balance = round(bankroll - total_staked, 2)
    conn = sqlite3.connect(DB_PATH)
    existing = conn.execute("SELECT id FROM bankroll WHERE date = ?", (today,)).fetchone()
    if existing:
        conn.execute(
            "UPDATE bankroll SET total_staked=?, num_picks=?, ending_balance=?, mode=? WHERE date=?",
            (total_staked, len(picks), ending_balance, mode, today),
        )
    else:
        conn.execute(
            """INSERT INTO bankroll
                (date, starting_balance, total_staked, num_picks, ending_balance, mode)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (today, bankroll, total_staked, len(picks), ending_balance, mode),
        )
    conn.commit()
    conn.close()
