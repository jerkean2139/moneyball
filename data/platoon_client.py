"""Platoon splits client — fetch L/R batting splits from MLB Stats API."""

import sys
import os
import sqlite3
from datetime import date

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import DB_PATH

import statsapi


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_table():
    conn = _conn()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS platoon_splits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            team_id INTEGER NOT NULL,
            stat_date TEXT NOT NULL,
            season INTEGER NOT NULL,
            vs_lhp_ops REAL,
            vs_lhp_woba REAL,
            vs_lhp_k_pct REAL,
            vs_rhp_ops REAL,
            vs_rhp_woba REAL,
            vs_rhp_k_pct REAL,
            platoon_advantage TEXT,
            platoon_delta REAL,
            UNIQUE(team_id, stat_date, season)
        );
    """)
    conn.close()


_ensure_table()


def fetch_platoon_splits(team_id: int, season: int = 2026) -> dict:
    """Fetch team batting splits vs LHP and RHP.

    Uses statsapi to get team hitting stats split by pitcher handedness.

    Returns
    -------
    dict
        Keys: vs_lhp_ops, vs_rhp_ops, vs_lhp_k_pct, vs_rhp_k_pct,
              platoon_advantage ("vs_lhp" or "vs_rhp" or "neutral"),
              platoon_delta (OPS difference, positive = better vs that hand)
    """
    print(f"[platoon_client] Fetching platoon splits for team {team_id}, season {season} ...")

    result = {
        "vs_lhp_ops": None, "vs_rhp_ops": None,
        "vs_lhp_k_pct": None, "vs_rhp_k_pct": None,
        "platoon_advantage": "neutral", "platoon_delta": 0.0,
    }

    # Try vsLHP split
    for hand, key_prefix in [("L", "vs_lhp"), ("R", "vs_rhp")]:
        try:
            data = statsapi.get("team_stats", {
                "teamId": team_id,
                "group": "hitting",
                "stats": f"vsPlayer",
                "season": season,
                "opposingPlayerOption": f"throws{hand}",
            })
        except Exception:
            # Fall back to statSplits
            try:
                data = statsapi.get("team_stats", {
                    "teamId": team_id,
                    "group": "hitting",
                    "stats": "statSplits",
                    "season": season,
                    "sitCodes": f"vl" if hand == "L" else "vr",
                })
            except Exception as exc:
                print(f"[platoon_client] Warning: could not fetch vs {hand}HP for team {team_id}: {exc}")
                continue

        stat_dict = {}
        for group in data.get("stats", []):
            for split in group.get("splits", []):
                stat_dict = split.get("stat", {})
                break
            if stat_dict:
                break

        if not stat_dict:
            continue

        try:
            ops = float(stat_dict.get("ops", 0))
        except (TypeError, ValueError):
            ops = None

        k_pct = None
        so = stat_dict.get("strikeOuts")
        pa = stat_dict.get("plateAppearances")
        if so and pa:
            try:
                k_pct = round(int(so) / int(pa), 3) if int(pa) > 0 else None
            except (TypeError, ValueError):
                pass

        result[f"{key_prefix}_ops"] = ops
        result[f"{key_prefix}_k_pct"] = k_pct

    # Calculate platoon advantage
    lhp_ops = result["vs_lhp_ops"]
    rhp_ops = result["vs_rhp_ops"]

    if lhp_ops is not None and rhp_ops is not None:
        delta = lhp_ops - rhp_ops
        result["platoon_delta"] = round(delta, 3)
        if delta > 0.030:
            result["platoon_advantage"] = "vs_lhp"  # team hits better vs LHP
        elif delta < -0.030:
            result["platoon_advantage"] = "vs_rhp"  # team hits better vs RHP
        else:
            result["platoon_advantage"] = "neutral"

    # Store
    today = date.today().isoformat()
    conn = _conn()
    try:
        conn.execute("""
            INSERT INTO platoon_splits
                (team_id, stat_date, season, vs_lhp_ops, vs_lhp_k_pct,
                 vs_rhp_ops, vs_rhp_k_pct, platoon_advantage, platoon_delta)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(team_id, stat_date, season) DO UPDATE SET
                vs_lhp_ops = excluded.vs_lhp_ops,
                vs_lhp_k_pct = excluded.vs_lhp_k_pct,
                vs_rhp_ops = excluded.vs_rhp_ops,
                vs_rhp_k_pct = excluded.vs_rhp_k_pct,
                platoon_advantage = excluded.platoon_advantage,
                platoon_delta = excluded.platoon_delta
        """, (team_id, today, season,
              result["vs_lhp_ops"], result["vs_lhp_k_pct"],
              result["vs_rhp_ops"], result["vs_rhp_k_pct"],
              result["platoon_advantage"], result["platoon_delta"]))
        conn.commit()
    except Exception as exc:
        print(f"[platoon_client] Error storing splits: {exc}")
        conn.rollback()
    finally:
        conn.close()

    print(f"[platoon_client] Team {team_id}: vs LHP OPS={lhp_ops}, vs RHP OPS={rhp_ops}, advantage={result['platoon_advantage']}")
    return result


def get_platoon_adjustment(team_id: int, opposing_pitcher_throws: str, game_date: str = None) -> float:
    """Get a platoon-based adjustment for the model.

    Parameters
    ----------
    team_id : int
    opposing_pitcher_throws : str — "L" or "R"
    game_date : str — for DB lookup

    Returns
    -------
    float — adjustment factor (-0.3 to +0.3) to add to offense composite
    """
    if not game_date:
        game_date = date.today().isoformat()

    conn = _conn()
    row = conn.execute(
        "SELECT * FROM platoon_splits WHERE team_id = ? ORDER BY stat_date DESC LIMIT 1",
        (team_id,)
    ).fetchone()
    conn.close()

    if not row:
        return 0.0

    lhp_ops = row["vs_lhp_ops"]
    rhp_ops = row["vs_rhp_ops"]

    if lhp_ops is None or rhp_ops is None:
        return 0.0

    league_avg_ops = 0.710

    if opposing_pitcher_throws == "L":
        # Team is facing a lefty
        team_ops_vs = lhp_ops
    elif opposing_pitcher_throws == "R":
        team_ops_vs = rhp_ops
    else:
        return 0.0

    # How much better/worse than league avg vs this hand
    delta = (team_ops_vs - league_avg_ops) / league_avg_ops
    # Clamp to [-0.3, +0.3]
    return max(-0.3, min(0.3, round(delta, 3)))
