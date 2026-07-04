"""Exponentially Weighted Team Batting — recency-weighted offensive performance."""

import sys
import os
import sqlite3

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import DB_PATH

# ── Constants ────────────────────────────────────────────────────────────────

DECAY_FACTOR = 0.95       # Weight multiplier per game back: 0.95^n
LOOKBACK_GAMES = 20       # Number of recent games to analyse
MAX_ADJUSTMENT = 0.30     # Cap for batting adjustment (positive or negative)


# ── helpers ──────────────────────────────────────────────────────────────────

def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ── public API ───────────────────────────────────────────────────────────────

def get_weighted_batting(team_id: int, game_date: str, opp_throws: str = None) -> dict:
    """Calculate exponentially weighted batting stats for a team.

    Looks at the team's last 20 completed games before game_date, weights
    each game with exponential decay (most recent = 1.0, then 0.95, 0.9025,
    etc.), and computes a weighted runs-per-game figure. Compares to the
    straight season average for a recency delta.

    Parameters
    ----------
    team_id : int
        The team_id to evaluate.
    game_date : str
        Reference date in YYYY-MM-DD format. Only completed games before
        this date are considered.
    opp_throws : str, optional
        Opposing pitcher's throwing hand ('L' or 'R'). When provided, games
        where the OPPOSING starter threw the same hand get full weight; games
        where the opposing starter threw the other hand get half weight. This
        approximates a vs-LHP / vs-RHP split — important because team wOBA
        can vary 60-80 points by handedness. None = no handedness weighting.

    Returns
    -------
    dict
        Keys:
        - weighted_rpg: float — exponentially weighted runs per game
        - season_rpg: float — straight season average from team_batting
        - recency_delta: float — (weighted_rpg - season_rpg) / season_rpg
        - sample_size: int — number of games used
        - trend: str — "hot", "cold", or "neutral"
        - games: list[dict] — individual game data with weights (for debugging)
    """
    print(f"[weighted_batting] Calculating weighted batting for team {team_id} "
          f"before {game_date} (opp_throws={opp_throws})...")

    result = {
        "weighted_rpg": 0.0,
        "season_rpg": 0.0,
        "recency_delta": 0.0,
        "sample_size": 0,
        "trend": "neutral",
        "games": [],
    }

    conn = _conn()

    # ── Fetch last N completed games for this team ───────────────────────────
    # When opp_throws is supplied, pull the opposing starter's hand so we can
    # downweight games where they faced the OTHER hand (rough vs-LHP/vs-RHP
    # split) — important because team wOBA varies 60-80 points by handedness.
    if opp_throws in ("L", "R"):
        rows = conn.execute(
            """
            SELECT g.game_id, g.game_date, g.home_team_id, g.away_team_id,
                   g.home_score, g.away_score,
                   CASE
                       WHEN g.home_team_id = ? THEN ap.throws
                       ELSE hp.throws
                   END AS opp_starter_throws
            FROM games g
            LEFT JOIN pitcher_stats hp ON hp.player_id = g.home_starter_id
            LEFT JOIN pitcher_stats ap ON ap.player_id = g.away_starter_id
            WHERE (g.home_team_id = ? OR g.away_team_id = ?)
              AND g.game_date < ?
              AND g.status IN ('Final', 'final', 'Game Over', 'game over',
                               'Completed Early', 'completed early')
              AND g.home_score IS NOT NULL
              AND g.away_score IS NOT NULL
            ORDER BY g.game_date DESC
            LIMIT ?
            """,
            (team_id, team_id, team_id, game_date, LOOKBACK_GAMES),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT game_id, game_date, home_team_id, away_team_id,
                   home_score, away_score,
                   NULL AS opp_starter_throws
            FROM games
            WHERE (home_team_id = ? OR away_team_id = ?)
              AND game_date < ?
              AND status IN ('Final', 'final', 'Game Over', 'game over',
                             'Completed Early', 'completed early')
              AND home_score IS NOT NULL
              AND away_score IS NOT NULL
            ORDER BY game_date DESC
            LIMIT ?
            """,
            (team_id, team_id, game_date, LOOKBACK_GAMES),
        ).fetchall()

    if not rows:
        print(f"[weighted_batting] No completed games found for team {team_id} "
              f"before {game_date}")
        conn.close()
        return result

    # ── Parse each game and apply exponential weight (+ handedness if asked) ─
    # rows are ordered most recent first (DESC), so index 0 = most recent
    game_data = []
    for i, row in enumerate(rows):
        is_home = (row["home_team_id"] == team_id)
        if is_home:
            runs_scored = int(row["home_score"])
        else:
            runs_scored = int(row["away_score"])

        weight = DECAY_FACTOR ** i  # i=0 → 1.0, i=1 → 0.95, i=2 → 0.9025, ...

        # Handedness adjustment: full weight on matching-hand games, half
        # weight on opposite-hand games. Unknown opp hand keeps full weight.
        if opp_throws in ("L", "R"):
            opp_hand = row["opp_starter_throws"]
            if opp_hand and opp_hand != opp_throws:
                weight *= 0.5

        game_data.append({
            "game_id": row["game_id"],
            "game_date": row["game_date"],
            "runs": runs_scored,
            "weight": round(weight, 4),
            "opp_throws": row["opp_starter_throws"],
        })

    sample_size = len(game_data)
    result["sample_size"] = sample_size
    result["games"] = game_data

    # ── Compute weighted runs per game ───────────────────────────────────────
    total_weighted_runs = sum(g["runs"] * g["weight"] for g in game_data)
    total_weight = sum(g["weight"] for g in game_data)

    weighted_rpg = round(total_weighted_runs / total_weight, 3) if total_weight > 0 else 0.0
    result["weighted_rpg"] = weighted_rpg

    # ── Straight average (unweighted) over the sample ────────────────────────
    sample_avg = round(sum(g["runs"] for g in game_data) / sample_size, 3) if sample_size > 0 else 0.0

    # ── Get season average from team_batting table ───────────────────────────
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

    season_rpg = float(season_row["runs_per_game"]) if season_row and season_row["runs_per_game"] else sample_avg
    result["season_rpg"] = round(season_rpg, 3)

    conn.close()

    # ── Compute recency delta ────────────────────────────────────────────────
    if season_rpg > 0:
        recency_delta = round((weighted_rpg - season_rpg) / season_rpg, 4)
    else:
        recency_delta = 0.0
    result["recency_delta"] = recency_delta

    # ── Determine trend ──────────────────────────────────────────────────────
    if recency_delta > 0.10:
        result["trend"] = "hot"
    elif recency_delta < -0.10:
        result["trend"] = "cold"
    else:
        result["trend"] = "neutral"

    print(f"[weighted_batting] Team {team_id}: weighted_rpg={weighted_rpg:.3f}, "
          f"season_rpg={season_rpg:.3f}, delta={recency_delta:+.4f}, "
          f"trend={result['trend']} ({sample_size} games)")

    return result


def get_batting_adjustment(team_id: int, game_date: str, opp_throws: str = None) -> float:
    """Compute a batting adjustment factor based on recency-weighted performance.

    Returns a float from -0.3 to +0.3 based on the recency_delta.
    This can be added directly to an offense composite score.

    The mapping is linear:
    - recency_delta of +0.50 or more  ->  +0.30
    - recency_delta of  0.00          ->   0.00
    - recency_delta of -0.50 or less  ->  -0.30

    Parameters
    ----------
    team_id : int
    game_date : str
    opp_throws : str, optional
        'L' or 'R' — opposing starter's hand. When set, recent games against
        the same-handed pitcher are full-weighted; opposite-hand games are
        half-weighted (rough vs-LHP/vs-RHP split).

    Returns
    -------
    float
        Adjustment from -0.3 to +0.3.
    """
    print(f"[weighted_batting] Computing batting adjustment for team {team_id} "
          f"on {game_date} (opp_throws={opp_throws})...")

    data = get_weighted_batting(team_id, game_date, opp_throws=opp_throws)

    if data["sample_size"] == 0:
        print(f"[weighted_batting] No data — returning 0.0 adjustment")
        return 0.0

    delta = data["recency_delta"]

    # Linear scale: delta of +-0.50 maps to +-0.30
    # adjustment = delta * 0.6, capped at +-0.30
    adjustment = delta * 0.6
    adjustment = max(-MAX_ADJUSTMENT, min(MAX_ADJUSTMENT, adjustment))
    adjustment = round(adjustment, 3)

    print(f"[weighted_batting] Team {team_id} batting adjustment: {adjustment:+.3f} "
          f"(delta={delta:+.4f}, trend={data['trend']})")

    return adjustment
