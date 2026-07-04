"""Team streak and momentum tracking — recent performance vs season average."""

import sys
import os
import sqlite3

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import DB_PATH


# ── helpers ──────────────────────────────────────────────────────────────────

def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ── public API ───────────────────────────────────────────────────────────────

def fetch_team_streaks(team_id: int, game_date: str) -> dict:
    """Calculate recent performance vs season averages for a team.

    Uses the existing games table to look at the last 7 and last 14
    completed games for the team (as home or away) before game_date.
    Compares recent runs per game to the season average from the
    team_batting table.

    Parameters
    ----------
    team_id : int
        The team_id to evaluate.
    game_date : str
        Reference date in YYYY-MM-DD format. Only games before this date
        are considered.

    Returns
    -------
    dict
        Keys:
        - last_7_record: str, e.g. "5-2"
        - last_7_rpg: float, runs per game over last 7
        - last_7_rapg: float, runs allowed per game over last 7
        - last_14_record: str, e.g. "9-5"
        - last_14_rpg: float, runs per game over last 14
        - last_14_rapg: float, runs allowed per game over last 14
        - season_rpg: float, season runs per game from team_batting
        - momentum: str, "hot" / "cold" / "neutral"
        - streak_adjustment: float, -0.3 to +0.3
    """
    print(f"[streaks_client] Calculating streaks for team {team_id} before {game_date}...")

    conn = _conn()

    # Default result for when no data is available
    default = {
        "last_7_record": "0-0",
        "last_7_rpg": 0.0,
        "last_7_rapg": 0.0,
        "last_14_record": "0-0",
        "last_14_rpg": 0.0,
        "last_14_rapg": 0.0,
        "season_rpg": 0.0,
        "momentum": "neutral",
        "streak_adjustment": 0.0,
    }

    # Fetch up to the last 14 completed games for this team before the given date
    rows = conn.execute(
        """
        SELECT game_id, home_team_id, away_team_id,
               home_score, away_score, game_date
        FROM games
        WHERE (home_team_id = ? OR away_team_id = ?)
          AND game_date < ?
          AND status IN ('Final', 'final', 'Game Over', 'game over',
                         'Completed Early', 'completed early')
          AND home_score IS NOT NULL
          AND away_score IS NOT NULL
        ORDER BY game_date DESC
        LIMIT 14
        """,
        (team_id, team_id, game_date),
    ).fetchall()

    if not rows:
        print(f"[streaks_client] No completed games found for team {team_id} before {game_date}")
        conn.close()
        return default

    # Parse game results
    games = []
    for row in rows:
        is_home = (row["home_team_id"] == team_id)
        if is_home:
            runs_scored = int(row["home_score"])
            runs_allowed = int(row["away_score"])
        else:
            runs_scored = int(row["away_score"])
            runs_allowed = int(row["home_score"])

        won = runs_scored > runs_allowed
        games.append({
            "game_id": row["game_id"],
            "game_date": row["game_date"],
            "runs_scored": runs_scored,
            "runs_allowed": runs_allowed,
            "won": won,
        })

    # Last 7 games
    last_7 = games[:7]
    last_7_wins = sum(1 for g in last_7 if g["won"])
    last_7_losses = len(last_7) - last_7_wins
    last_7_rs = sum(g["runs_scored"] for g in last_7)
    last_7_ra = sum(g["runs_allowed"] for g in last_7)
    last_7_rpg = round(last_7_rs / len(last_7), 2) if last_7 else 0.0
    last_7_rapg = round(last_7_ra / len(last_7), 2) if last_7 else 0.0

    # Last 14 games
    last_14 = games[:14]
    last_14_wins = sum(1 for g in last_14 if g["won"])
    last_14_losses = len(last_14) - last_14_wins
    last_14_rs = sum(g["runs_scored"] for g in last_14)
    last_14_ra = sum(g["runs_allowed"] for g in last_14)
    last_14_rpg = round(last_14_rs / len(last_14), 2) if last_14 else 0.0
    last_14_rapg = round(last_14_ra / len(last_14), 2) if last_14 else 0.0

    # Get season average from team_batting table
    season_row = conn.execute(
        """
        SELECT runs_per_game
        FROM team_batting
        WHERE team_id = ?
        ORDER BY stat_date DESC
        LIMIT 1
        """,
        (team_id,),
    ).fetchone()

    season_rpg = float(season_row["runs_per_game"]) if season_row and season_row["runs_per_game"] else 0.0

    conn.close()

    pyth_diff = 0.0

    # Momentum uses W/L record as primary signal (what actually happened),
    # with run differential as confirmation. RPG vs season is tertiary —
    # a team scoring fewer runs isn't "cold" if they're winning close games.
    momentum = "neutral"
    streak_adjustment = 0.0

    if len(last_7) >= 4:
        win_pct_7 = last_7_wins / len(last_7)
        run_diff_7 = last_7_rpg - last_7_rapg  # positive = outscoring opponents

        # Pythagorean regression signal: teams with run-diff >> W/L are
        # likely to regress; teams with W/L >> run-diff are lucky/unlucky.
        if len(last_14) >= 8:
            expected_wins_14 = (last_14_rpg ** 1.83) / (last_14_rpg ** 1.83 + last_14_rapg ** 1.83) * len(last_14)
            pyth_diff = last_14_wins - expected_wins_14  # positive = lucky
        else:
            pyth_diff = 0.0

        # Primary: win% over last 7
        if win_pct_7 >= 0.714 and run_diff_7 > 0.3:   # 5-2+ AND outscoring
            momentum = "hot"
            streak_adjustment = 0.20
        elif win_pct_7 <= 0.286 and run_diff_7 < -0.3:  # 2-5 or worse AND being outscored
            momentum = "cold"
            streak_adjustment = -0.20
        elif win_pct_7 >= 0.714:                         # winning but run diff neutral
            momentum = "hot"
            streak_adjustment = 0.12
        elif win_pct_7 <= 0.286:                         # losing but run diff neutral
            momentum = "cold"
            streak_adjustment = -0.12

        # Pythagorean correction: lucky winners are regression candidates
        # Dampen hot streak adj if team is winning more than their run diff suggests
        if pyth_diff > 2.0 and momentum == "hot":
            streak_adjustment *= 0.5   # regression candidate — temper enthusiasm
        elif pyth_diff < -2.0 and momentum == "cold":
            streak_adjustment *= 0.5   # unlucky team, likely to bounce back

        streak_adjustment = max(-0.3, min(0.3, streak_adjustment))
    elif season_rpg > 0:
        # Fallback for small sample: use RPG vs season average
        pct_diff = (last_7_rpg - season_rpg) / season_rpg
        if pct_diff > 0.20:
            momentum = "hot"
            streak_adjustment = 0.10
        elif pct_diff < -0.20:
            momentum = "cold"
            streak_adjustment = -0.10

    result = {
        "last_7_record": f"{last_7_wins}-{last_7_losses}",
        "last_7_rpg": last_7_rpg,
        "last_7_rapg": last_7_rapg,
        "last_14_record": f"{last_14_wins}-{last_14_losses}",
        "last_14_rpg": last_14_rpg,
        "last_14_rapg": last_14_rapg,
        "season_rpg": round(season_rpg, 2),
        "momentum": momentum,
        "streak_adjustment": streak_adjustment,
        "regression_candidate": abs(pyth_diff) > 2.0 if len(last_14) >= 8 else False,
        "pyth_luck": round(pyth_diff, 1) if len(last_14) >= 8 else 0.0,
    }

    print(
        f"[streaks_client] Team {team_id}: "
        f"L7 {result['last_7_record']} ({last_7_rpg} RPG), "
        f"L14 {result['last_14_record']} ({last_14_rpg} RPG), "
        f"Season {season_rpg:.2f} RPG → {momentum} (adj: {streak_adjustment:+.3f})"
    )
    return result
