"""Moneyball AI — Live/In-Game Model

Runs mid-game to find live betting edges by comparing pre-game predictions
to current game state. Key signals:
  1. Starting pitcher pulled early (before 5th) with bullpen mismatch
  2. Score doesn't match pre-game model (heavy fav down early = live value)
  3. High pitch count (>90) with starter still in = imminent bullpen transition
"""

import sys
import os
import json
import sqlite3
import math
from datetime import date, datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config import DB_PATH, MIN_EDGE_PCT, MODEL_VERSION

# Minimum edge for live picks (slightly higher than pre-game due to uncertainty)
LIVE_MIN_EDGE = 0.05

# Win probability adjustments by score differential and inning
# Based on historical MLB win expectancy tables
WIN_EXPECTANCY = {
    # (score_diff, inning) → approximate win probability for the leading team
    # score_diff > 0 means leading, inning is 1-9
    (1, 1): 0.56, (1, 2): 0.57, (1, 3): 0.59, (1, 4): 0.61,
    (1, 5): 0.64, (1, 6): 0.68, (1, 7): 0.73, (1, 8): 0.80, (1, 9): 0.87,
    (2, 1): 0.62, (2, 2): 0.64, (2, 3): 0.67, (2, 4): 0.70,
    (2, 5): 0.74, (2, 6): 0.79, (2, 7): 0.84, (2, 8): 0.89, (2, 9): 0.94,
    (3, 1): 0.68, (3, 2): 0.71, (3, 3): 0.74, (3, 4): 0.78,
    (3, 5): 0.82, (3, 6): 0.86, (3, 7): 0.90, (3, 8): 0.94, (3, 9): 0.97,
    (0, 1): 0.50, (0, 2): 0.50, (0, 3): 0.50, (0, 4): 0.50,
    (0, 5): 0.50, (0, 6): 0.50, (0, 7): 0.50, (0, 8): 0.50, (0, 9): 0.50,
}


def fetch_live_game_data(game_id: int) -> dict:
    """Fetch live game data from the MLB Stats API.

    Uses statsapi.get('game', {'gamePk': game_id}) to retrieve the current
    game state including score, inning, pitch count, and pitcher info.

    Args:
        game_id: MLB game PK

    Returns:
        dict with: inning, outs, home_score, away_score,
                   home_pitcher: {name, pitch_count, ip},
                   away_pitcher: {name, pitch_count, ip},
                   runners, status
    """
    try:
        import statsapi
        data = statsapi.get('game', {'gamePk': game_id})
    except ImportError:
        print("  [live_model] statsapi not installed — pip install MLB-StatsAPI")
        return {}
    except Exception as exc:
        print(f"  [live_model] Error fetching game {game_id}: {exc}")
        return {}

    result = {
        "game_id": game_id,
        "inning": 0,
        "inning_half": "top",
        "outs": 0,
        "home_score": 0,
        "away_score": 0,
        "home_pitcher": {"name": "Unknown", "pitch_count": 0, "ip": 0.0},
        "away_pitcher": {"name": "Unknown", "pitch_count": 0, "ip": 0.0},
        "runners": [],
        "status": "Unknown",
    }

    try:
        game_data = data.get("gameData", {})
        live_data = data.get("liveData", {})

        # Game status
        status = game_data.get("status", {})
        result["status"] = status.get("detailedState", "Unknown")

        # If game hasn't started or is over, return early
        if result["status"] in ("Pre-Game", "Warmup", "Scheduled", "Postponed"):
            return result
        if result["status"] in ("Final", "Game Over", "Completed Early"):
            result["status"] = "Final"
            # Still populate scores
            linescore = live_data.get("linescore", {})
            result["home_score"] = linescore.get("teams", {}).get("home", {}).get("runs", 0)
            result["away_score"] = linescore.get("teams", {}).get("away", {}).get("runs", 0)
            result["inning"] = linescore.get("currentInning", 9)
            return result

        # Linescore — score, inning, outs
        linescore = live_data.get("linescore", {})
        result["inning"] = linescore.get("currentInning", 1)
        result["inning_half"] = linescore.get("inningHalf", "Top").lower()
        result["outs"] = linescore.get("outs", 0)
        result["home_score"] = linescore.get("teams", {}).get("home", {}).get("runs", 0)
        result["away_score"] = linescore.get("teams", {}).get("away", {}).get("runs", 0)

        # Runners
        offense = linescore.get("offense", {})
        runners = []
        if offense.get("first"):
            runners.append("1B")
        if offense.get("second"):
            runners.append("2B")
        if offense.get("third"):
            runners.append("3B")
        result["runners"] = runners

        # Current pitchers — extract from boxscore
        boxscore = live_data.get("boxscore", {})
        teams = boxscore.get("teams", {})

        for side in ("home", "away"):
            team_data = teams.get(side, {})
            pitchers_list = team_data.get("pitchers", [])
            players = team_data.get("players", {})

            # The current pitcher is the last one in the pitchers list
            if pitchers_list:
                current_pid = pitchers_list[-1]
                player_key = f"ID{current_pid}"
                player_data = players.get(player_key, {})
                person = player_data.get("person", {})
                stats = player_data.get("stats", {}).get("pitching", {})

                result[f"{side}_pitcher"] = {
                    "name": person.get("fullName", "Unknown"),
                    "player_id": current_pid,
                    "pitch_count": stats.get("numberOfPitches", 0),
                    "ip": _parse_ip(stats.get("inningsPitched", "0.0")),
                    "hits": stats.get("hits", 0),
                    "runs": stats.get("runs", 0),
                    "strikeouts": stats.get("strikeOuts", 0),
                    "walks": stats.get("baseOnBalls", 0),
                    "is_starter": len(pitchers_list) == 1,
                }

    except Exception as exc:
        print(f"  [live_model] Error parsing game {game_id} data: {exc}")

    return result


def _parse_ip(ip_str: str) -> float:
    """Parse innings pitched string (e.g. '5.2' means 5 and 2/3 innings)."""
    try:
        parts = str(ip_str).split(".")
        full = int(parts[0])
        if len(parts) > 1:
            thirds = int(parts[1])
            return full + thirds / 3.0
        return float(full)
    except (ValueError, IndexError):
        return 0.0


def _score_based_win_prob(score_diff: int, inning: int) -> float:
    """Estimate win probability based on score differential and inning.

    Uses historical MLB win expectancy. Returns probability for the
    leading team (or 0.5 if tied).
    """
    if score_diff == 0:
        return 0.50

    abs_diff = min(abs(score_diff), 3)  # cap lookup at 3-run lead
    clamped_inning = max(1, min(inning, 9))
    base_prob = WIN_EXPECTANCY.get((abs_diff, clamped_inning), 0.50)

    # For leads > 3 runs, add a small bonus per extra run
    if abs(score_diff) > 3:
        extra = (abs(score_diff) - 3) * 0.02
        base_prob = min(0.99, base_prob + extra)

    return base_prob


def _assess_pitcher_situation(live_data: dict, side: str,
                              features: dict) -> dict:
    """Assess the current pitcher situation for live edge signals.

    Returns dict with signal type and reasoning.
    """
    pitcher = live_data.get(f"{side}_pitcher", {})
    signals = []

    pitch_count = pitcher.get("pitch_count", 0)
    ip = pitcher.get("ip", 0.0)
    is_starter = pitcher.get("is_starter", True)
    inning = live_data.get("inning", 1)

    # Signal 1: Starter pulled early (before 5th inning)
    if not is_starter and inning < 5:
        signals.append({
            "type": "early_pull",
            "severity": "high",
            "detail": (f"{side.title()} starter pulled in inning {inning}. "
                      f"Bullpen now in play — check bullpen quality mismatch."),
        })

    # Signal 2: High pitch count, starter still in
    if is_starter and pitch_count > 90:
        urgency = "imminent" if pitch_count > 100 else "approaching"
        signals.append({
            "type": "high_pitch_count",
            "severity": "medium",
            "detail": (f"{side.title()} starter at {pitch_count} pitches "
                      f"({ip:.1f} IP). Bullpen transition {urgency}."),
        })

    # Signal 3: Starter struggling (high runs/IP ratio)
    if is_starter and ip > 0:
        runs = pitcher.get("runs", 0)
        runs_per_ip = runs / ip
        if runs_per_ip > 2.0 and ip >= 1.0:
            signals.append({
                "type": "starter_struggling",
                "severity": "high",
                "detail": (f"{side.title()} starter {pitcher.get('name', '?')} "
                          f"allowing {runs} runs in {ip:.1f} IP. "
                          f"May be pulled soon."),
            })

    return {
        "side": side,
        "pitcher_name": pitcher.get("name", "Unknown"),
        "pitch_count": pitch_count,
        "ip": ip,
        "is_starter": is_starter,
        "signals": signals,
    }


def find_live_edges(game_id: int, pregame_prediction: dict,
                    features: dict) -> list:
    """Find live betting edges by comparing pre-game prediction to current state.

    Compares the pre-game win probability to the current implied probability
    from the score/inning situation. If the pre-game model still rates a team
    significantly higher than the current score implies, that is a live edge.

    Args:
        game_id: MLB game PK
        pregame_prediction: output from score_game() (home_win_prob, etc.)
        features: feature dict from build_feature_vector()

    Returns:
        list of live pick suggestions with reasoning
    """
    live = fetch_live_game_data(game_id)

    if not live or live.get("status") in ("Pre-Game", "Warmup", "Scheduled",
                                           "Postponed", "Final", "Unknown"):
        return []

    inning = live.get("inning", 1)
    home_score = live.get("home_score", 0)
    away_score = live.get("away_score", 0)
    score_diff = home_score - away_score  # positive = home leading

    edges = []

    # Pre-game probabilities
    pregame_home = pregame_prediction.get("home_win_prob", 0.5)
    pregame_away = pregame_prediction.get("away_win_prob", 0.5)

    # Current score-implied probability
    if score_diff >= 0:
        score_home_prob = _score_based_win_prob(score_diff, inning)
    else:
        score_home_prob = 1 - _score_based_win_prob(abs(score_diff), inning)

    score_away_prob = 1 - score_home_prob

    # Assess pitcher situations for both sides
    home_pitcher_sit = _assess_pitcher_situation(live, "home", features)
    away_pitcher_sit = _assess_pitcher_situation(live, "away", features)

    # Bullpen quality adjustment
    bullpen_delta = features.get("bullpen_composite_delta", 0)

    # Adjust model probability based on what has happened:
    # If the pre-game favorite is trailing, the live model still accounts
    # for their quality, but discounted by the current deficit.
    # Blend: 40% pre-game model + 60% score-based (score matters more as game progresses)
    progress_factor = min(inning / 9.0, 1.0)  # 0.0 (start) → 1.0 (9th)
    pregame_weight = max(0.20, 0.50 - progress_factor * 0.30)
    score_weight = 1.0 - pregame_weight

    adjusted_home_prob = pregame_weight * pregame_home + score_weight * score_home_prob
    adjusted_away_prob = 1 - adjusted_home_prob

    # Apply bullpen factor if starter has been pulled or is about to be
    for pit_sit in [home_pitcher_sit, away_pitcher_sit]:
        for signal in pit_sit.get("signals", []):
            if signal["type"] in ("early_pull", "high_pitch_count"):
                if pit_sit["side"] == "home" and bullpen_delta > 0.3:
                    # Home bullpen is better — slight boost
                    adjusted_home_prob += 0.02
                    adjusted_away_prob -= 0.02
                elif pit_sit["side"] == "away" and bullpen_delta < -0.3:
                    # Away bullpen is better — slight boost to away
                    adjusted_away_prob += 0.02
                    adjusted_home_prob -= 0.02

    # Clamp probabilities
    adjusted_home_prob = max(0.05, min(0.95, adjusted_home_prob))
    adjusted_away_prob = 1 - adjusted_home_prob

    # --- Edge Detection ---

    # Edge 1: Pre-game favorite trailing but model still likes them
    # e.g., 70% pre-game fav is down 1-0 in the 3rd → live ML might be +120
    #        but adjusted model says 58% → edge vs the +120 line

    # Check home side
    home_live_edge = adjusted_home_prob - score_home_prob
    if home_live_edge >= LIVE_MIN_EDGE:
        reasoning_parts = [
            f"HOME LIVE EDGE: Pre-game model had home at {pregame_home:.0%}.",
            f"Score: {home_score}-{away_score} in {_ordinal(inning)}.",
            f"Score implies ~{score_home_prob:.0%} but adjusted model says {adjusted_home_prob:.0%}.",
            f"Edge: {home_live_edge:.1%}.",
        ]

        # Add pitcher situation context
        for pit_sit in [home_pitcher_sit, away_pitcher_sit]:
            for signal in pit_sit.get("signals", []):
                reasoning_parts.append(signal["detail"])

        edges.append({
            "game_id": game_id,
            "type": "live_ml",
            "side": "home",
            "adjusted_prob": round(adjusted_home_prob, 4),
            "score_implied_prob": round(score_home_prob, 4),
            "edge_pct": round(home_live_edge, 4),
            "inning": inning,
            "score": f"{away_score}-{home_score}",
            "reasoning": " ".join(reasoning_parts),
            "pitcher_signals": (home_pitcher_sit.get("signals", []) +
                               away_pitcher_sit.get("signals", [])),
            "confidence_level": ("high" if home_live_edge >= 0.10 else
                                "medium" if home_live_edge >= 0.07 else "low"),
        })

    # Check away side
    away_live_edge = adjusted_away_prob - score_away_prob
    if away_live_edge >= LIVE_MIN_EDGE:
        reasoning_parts = [
            f"AWAY LIVE EDGE: Pre-game model had away at {pregame_away:.0%}.",
            f"Score: {away_score}-{home_score} in {_ordinal(inning)}.",
            f"Score implies ~{score_away_prob:.0%} but adjusted model says {adjusted_away_prob:.0%}.",
            f"Edge: {away_live_edge:.1%}.",
        ]

        for pit_sit in [home_pitcher_sit, away_pitcher_sit]:
            for signal in pit_sit.get("signals", []):
                reasoning_parts.append(signal["detail"])

        edges.append({
            "game_id": game_id,
            "type": "live_ml",
            "side": "away",
            "adjusted_prob": round(adjusted_away_prob, 4),
            "score_implied_prob": round(score_away_prob, 4),
            "edge_pct": round(away_live_edge, 4),
            "inning": inning,
            "score": f"{away_score}-{home_score}",
            "reasoning": " ".join(reasoning_parts),
            "pitcher_signals": (home_pitcher_sit.get("signals", []) +
                               away_pitcher_sit.get("signals", [])),
            "confidence_level": ("high" if away_live_edge >= 0.10 else
                                "medium" if away_live_edge >= 0.07 else "low"),
        })

    return edges


def _ordinal(n: int) -> str:
    """Convert integer to ordinal string (1st, 2nd, 3rd, etc.)."""
    if 11 <= n % 100 <= 13:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def run_live_scan(game_date: str = None) -> list:
    """Scan all in-progress games for live betting edges.

    Loads today's games from the database, fetches live data for each
    in-progress game, and compares against pre-game predictions.

    Args:
        game_date: ISO date string (defaults to today)

    Returns:
        list of all live edges found across all games
    """
    if not game_date:
        game_date = date.today().isoformat()

    print(f"\n[live_model] Live scan for {game_date}")
    print(f"{'='*50}")

    all_edges = []

    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
    except Exception as exc:
        print(f"  [live_model] Database error: {exc}")
        return []

    # Load today's games
    try:
        games = conn.execute(
            "SELECT * FROM games WHERE game_date = ?", (game_date,)
        ).fetchall()
    except Exception as exc:
        print(f"  [live_model] Error loading games: {exc}")
        conn.close()
        return []

    if not games:
        print("  [live_model] No games found for today")
        conn.close()
        return []

    print(f"  [live_model] Found {len(games)} game(s) scheduled")

    for game in games:
        gid = game["game_id"]

        # Load pre-game prediction
        pred_row = conn.execute(
            "SELECT * FROM predictions WHERE game_id = ? ORDER BY rowid DESC LIMIT 1",
            (gid,)
        ).fetchone()

        if not pred_row:
            print(f"  [live_model] Game {gid}: no pre-game prediction — skipping")
            continue

        pregame_prediction = {
            "home_win_prob": pred_row["home_win_prob"],
            "away_win_prob": pred_row["away_win_prob"],
            "predicted_total": pred_row["predicted_total"],
            "confidence": pred_row["confidence"],
        }

        # Load features
        features = {}
        features_json = pred_row["features_json"] if "features_json" in pred_row.keys() else None
        if features_json:
            try:
                features = json.loads(features_json)
            except (json.JSONDecodeError, TypeError):
                pass

        # Get team names for display
        home_team = conn.execute(
            "SELECT abbreviation FROM teams WHERE team_id = ?",
            (game["home_team_id"],)
        ).fetchone()
        away_team = conn.execute(
            "SELECT abbreviation FROM teams WHERE team_id = ?",
            (game["away_team_id"],)
        ).fetchone()
        home_abbr = home_team["abbreviation"] if home_team else "HOME"
        away_abbr = away_team["abbreviation"] if away_team else "AWAY"
        game_label = f"{away_abbr} @ {home_abbr}"

        print(f"\n  [live_model] Checking {game_label} (game_id={gid})...")

        # Fetch live data and find edges
        try:
            edges = find_live_edges(gid, pregame_prediction, features)
        except Exception as exc:
            print(f"  [live_model] Error scanning {game_label}: {exc}")
            continue

        if edges:
            for edge in edges:
                edge["game_label"] = game_label
                edge["home_abbr"] = home_abbr
                edge["away_abbr"] = away_abbr
                side_abbr = home_abbr if edge["side"] == "home" else away_abbr

                print(f"  >>> LIVE EDGE: {game_label} | {side_abbr} ML | "
                      f"Score {edge['score']} ({_ordinal(edge['inning'])}) | "
                      f"Model {edge['adjusted_prob']:.0%} vs implied {edge['score_implied_prob']:.0%} | "
                      f"Edge {edge['edge_pct']:.1%} [{edge['confidence_level'].upper()}]")

                for signal in edge.get("pitcher_signals", []):
                    print(f"      {signal['type']}: {signal['detail']}")

            all_edges.extend(edges)
        else:
            # Fetch basic live info for status display
            try:
                live = fetch_live_game_data(gid)
                status = live.get("status", "Unknown")
                if status in ("In Progress", "Manager challenge"):
                    print(f"    {status} | {live.get('away_score', 0)}-{live.get('home_score', 0)} "
                          f"({_ordinal(live.get('inning', 0))}) | No edge")
                elif status in ("Pre-Game", "Warmup", "Scheduled"):
                    print(f"    {status} — not started yet")
                elif status in ("Final", "Game Over"):
                    print(f"    Final: {live.get('away_score', 0)}-{live.get('home_score', 0)}")
                else:
                    print(f"    Status: {status}")
            except Exception:
                print(f"    Could not fetch live status")

    conn.close()

    print(f"\n{'='*50}")
    print(f"[live_model] Scan complete: {len(all_edges)} live edge(s) found")

    # Push to Telegram if any medium/high confidence edges found
    if all_edges:
        try:
            from dotenv import load_dotenv
            load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))
            from notifications import send_live_alert
            send_live_alert(all_edges, suppress_low=True)
        except Exception as exc:
            print(f"[live_model] Telegram alert error: {exc}")

    return all_edges


if __name__ == "__main__":
    import sys as _sys

    scan_date = _sys.argv[1] if len(_sys.argv) > 1 else None
    edges = run_live_scan(scan_date)

    if edges:
        print(f"\n{'='*60}")
        print(f"LIVE EDGES SUMMARY")
        print(f"{'='*60}")
        for i, edge in enumerate(edges, 1):
            label = edge.get("game_label", "???")
            side = edge.get("side", "?")
            side_abbr = (edge.get("home_abbr") if side == "home"
                        else edge.get("away_abbr", "?"))
            print(f"\n  #{i} {label}")
            print(f"     Side: {side_abbr} LIVE ML")
            print(f"     Score: {edge['score']} ({_ordinal(edge['inning'])})")
            print(f"     Model: {edge['adjusted_prob']:.0%} | "
                  f"Implied: {edge['score_implied_prob']:.0%} | "
                  f"Edge: {edge['edge_pct']:.1%}")
            print(f"     Confidence: {edge['confidence_level'].upper()}")
            print(f"     {edge['reasoning'][:200]}")
    else:
        print("\n  No live edges found. Games may not be in progress.")
