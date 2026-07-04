#!/usr/bin/env python3
"""Moneyball AI — Daily Pipeline

Recommended cron (server-side):
    30 9 * * *  run_daily.py    # 9:30 AM ET — main card

Collects data, scores games, builds betting card, and notifies. The 9:30 ET
slot matches the "today's picks will follow at 9:30 AM ET" line in the
results-briefing template (notifications.py); keep them in sync if you change
the cron.
"""
import sys, os, json, sqlite3, time
from datetime import date, datetime

sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

from config import (DB_PATH, MODE, MODEL_VERSION, MIN_CONFIDENCE, MIN_EDGE_PCT, unit_value)
from data.collector import collect
from data.odds_client import generate_synthetic_odds, american_to_implied, implied_to_american, fetch_odds
from data.clv_tracker import get_clv_summary
from data.lineup_client import fetch_lineups
from data.umpire_client import fetch_umpire
from data.streaks_client import fetch_team_streaks
from data.platoon_client import get_platoon_adjustment
from data.line_movement import detect_line_movement
from data.travel_rest import get_rest_factor
from data.catcher_client import get_catcher_adjustment
from data.weighted_batting import get_batting_adjustment
from strategy.f5_bets import find_f5_picks
from strategy.alt_lines import find_alt_line_picks
from model.features import build_feature_vector
from model.scorer import score_game
from model.edge_finder import find_edge
from strategy.kelly import kelly_stake, confidence_to_units, calculate_potential_payout
from strategy.risk import rate_risk, risk_label
from strategy.bankroll import get_current_bankroll, get_daily_limits, enforce_limits, record_daily
from output.card_builder import build_card
from notifications import send_all

def review_recent_results(game_date: str) -> dict:
    """Step 0: Review last 14 days of settled picks before scoring today.
    Returns a summary dict with win rates, cold streak flags, and bet type breakdown.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    rows = conn.execute(
        """SELECT game_date, bet_type, result, edge_pct, confidence, stake, actual_payout
           FROM picks
           WHERE game_date < ? AND game_date >= date(?, '-14 days')
             AND result IN ('won','lost','push')
           ORDER BY game_date DESC""",
        (game_date, game_date)
    ).fetchall()
    conn.close()

    if not rows:
        print("[review] No prior results found — first week of tracking.")
        return {"cold_streak": False, "win_rate_7d": None, "days_tracked": 0}

    total = len(rows)
    wins = sum(1 for r in rows if r["result"] == "won")
    losses = sum(1 for r in rows if r["result"] == "lost")
    net_pnl = sum((r["actual_payout"] - r["stake"]) if r["result"] == "won"
                  else (-r["stake"] if r["result"] == "lost" else 0) for r in rows)

    # Last 7 days only
    rows_7d = [r for r in rows if r["game_date"] >= _days_ago(game_date, 7)]
    wins_7d = sum(1 for r in rows_7d if r["result"] == "won")
    win_rate_7d = wins_7d / len(rows_7d) if rows_7d else None

    # Breakdown by bet type
    by_type = {}
    for r in rows:
        bt = r["bet_type"]
        by_type.setdefault(bt, {"w": 0, "l": 0})
        if r["result"] == "won":
            by_type[bt]["w"] += 1
        elif r["result"] == "lost":
            by_type[bt]["l"] += 1

    # Cold streak = lost last 4+ in a row
    streak = 0
    for r in rows:
        if r["result"] == "lost":
            streak += 1
        else:
            break
    cold_streak = streak >= 4

    print(f"\n{'='*60}")
    print(f"RESULTS REVIEW — Last 14 Days (before {game_date})")
    print(f"{'='*60}")
    print(f"  Overall:  {wins}W-{losses}L | Net P&L: ${net_pnl:+.2f}")
    if win_rate_7d is not None:
        print(f"  Last 7d:  {wins_7d}W-{len(rows_7d)-wins_7d}L | Win rate: {win_rate_7d:.0%}")
    for bt, rec in sorted(by_type.items()):
        total_bt = rec["w"] + rec["l"]
        wr = rec["w"] / total_bt if total_bt else 0
        print(f"  {bt:14s}: {rec['w']}W-{rec['l']}L ({wr:.0%})")
    if cold_streak:
        print(f"  ⚠️  COLD STREAK: {streak} consecutive losses — applying +5% edge minimum today")
    print()

    return {
        "cold_streak": cold_streak,
        "cold_streak_len": streak,
        "win_rate_7d": win_rate_7d,
        "net_pnl_14d": net_pnl,
        "by_type": by_type,
        "days_tracked": len(set(r["game_date"] for r in rows)),
    }


def _days_ago(game_date: str, n: int) -> str:
    from datetime import timedelta
    return (date.fromisoformat(game_date) - timedelta(days=n)).isoformat()


def _american_to_decimal(odds: int) -> float:
    return (odds / 100 + 1) if odds > 0 else (100 / abs(odds) + 1)

def _decimal_to_american(dec: float) -> int:
    if dec >= 2.0:
        return int((dec - 1) * 100)
    return int(-100 / (dec - 1))

def _build_parlays(approved: list, uv: float) -> list:
    """Build 2–5 leg parlays from today's best straight picks.

    Rules:
    - Only ML and F5 ML picks (run lines too volatile in parlays)
    - Min 65% confidence per leg
    - One pick per game max
    - Build best 2-leg, 3-leg, 4-leg, 5-leg (if enough qualify)
    - 1u stake per parlay
    """
    import itertools

    eligible = [
        p for p in approved
        if p.get("bet_type") in ("moneyline", "f5_ml")
        and p.get("confidence", 0) >= 65
    ]

    # Deduplicate to one pick per game (highest confidence)
    by_game: dict = {}
    for p in eligible:
        gid = p["game_id"]
        if gid not in by_game or p["confidence"] > by_game[gid]["confidence"]:
            by_game[gid] = p
    pool = sorted(by_game.values(), key=lambda x: -x.get("confidence", 0))

    if len(pool) < 2:
        return []

    parlays = []
    for n_legs in range(2, min(6, len(pool) + 1)):
        # Find best combo of n_legs by combined model probability
        best_combo = None
        best_prob = 0.0
        for combo in itertools.combinations(pool[:8], n_legs):  # limit search to top 8
            # Model probability ≈ implied + edge
            probs = [american_to_implied(p["odds"]) + p.get("edge_pct", 0) for p in combo]
            combined = 1.0
            for prob in probs:
                combined *= min(0.95, max(0.51, prob))
            if combined > best_prob:
                best_prob = combined
                best_combo = combo

        if not best_combo:
            continue

        # Calculate parlay decimal odds and American odds
        parlay_decimal = 1.0
        for p in best_combo:
            parlay_decimal *= _american_to_decimal(p["odds"])
        parlay_american = _decimal_to_american(parlay_decimal)

        implied_prob = 1.0 / parlay_decimal
        ev = best_prob - implied_prob

        # Only include if positive EV
        if ev < 0.01:
            continue

        stake = round(uv, 2)  # 1u per parlay
        payout = calculate_potential_payout(stake, parlay_american)
        leg_labels = [f"{p['side']} ({p['odds']:+d})" for p in best_combo]
        game_label = f"{n_legs}-Leg Parlay"

        parlays.append({
            "game_id":        best_combo[0]["game_id"],
            "game":           game_label,
            "game_time":      "",
            "bet_type":       "parlay",
            "side":           game_label,
            "odds":           parlay_american,
            "units":          1.0,
            "stake":          stake,
            "potential_payout": payout,
            "confidence":     int(best_prob * 100),
            "edge_pct":       round(ev, 4),
            "reasoning":      f"Parlay EV {ev:.1%} | Combined prob {best_prob:.1%}",
            "parlay_legs":    leg_labels,
            "risk_rating":    4,
            "risk_label":     "High",
            "top_factors":    [],
            "tag":            f"{n_legs}-LEG PARLAY",
        })

    return parlays


def run(game_date: str = None):
    if not game_date:
        game_date = date.today().isoformat()

    start_time = time.time()

    # Step 0: Review yesterday's results and recent performance
    review = review_recent_results(game_date)
    # If model is in a cold streak, tighten the edge minimum for today
    effective_min_edge = MIN_EDGE_PCT * 1.5 if review.get("cold_streak") else MIN_EDGE_PCT

    # CLV multiplier per bet_type — Kelly stake gets scaled by this when
    # sizing each pick. We require at least 50 settled CLV records before
    # trusting a bet_type's CLV signal; below that, multiplier defaults to 1.0.
    # Multiplier formula: 1 + 5 * avg_clv, clamped to [0.5, 1.5]. Avg CLV of
    # +0.04 (4% beat the close) → 1.20× sizing; -0.04 → 0.80×; +0.10 → caps
    # at 1.50×. Bet types with negative CLV get sized down so the model
    # spends fewer units on markets where it isn't beating the close. (audit I5)
    clv_multipliers: dict = {}
    try:
        clv_summary = get_clv_summary()
        for bt, stats in (clv_summary.get("by_bet_type") or {}).items():
            n = stats.get("total_picks", 0)
            avg_clv = stats.get("avg_clv", 0.0)
            if n >= 50:
                mult = max(0.5, min(1.5, 1.0 + 5.0 * avg_clv))
                clv_multipliers[bt] = round(mult, 3)
        if clv_multipliers:
            print(f"[run_daily] CLV multipliers: {clv_multipliers}")
    except Exception as exc:
        print(f"[run_daily] CLV summary unavailable (non-fatal): {exc}")

    # Step 1: Collect all data
    games = collect(game_date)
    if not games:
        print("No games to analyze.")
        return None

    bankroll = get_current_bankroll()
    limits = get_daily_limits(bankroll)
    uv = unit_value(bankroll)

    # Fetch real market odds before scoring so totals/spreads use real lines
    try:
        fetch_odds()
    except Exception as exc:
        print(f"[run_daily] Odds fetch warning: {exc}")

    print(f"\n{'='*60}")
    print(f"MONEYBALL AI — Scoring & Strategy")
    print(f"Bankroll: ${bankroll:.2f} | Unit: ${uv:.2f} | Mode: {MODE}")
    print(f"{'='*60}\n")

    # Step 2: Load stats from DB for each game
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    all_picks = []
    all_game_reviews = []

    for game in games:
        gid = game["game_id"]

        # Skip already-finished games
        if game.get("status") in ("Final", "Game Over"):
            continue

        # Load pitcher stats
        home_p_stats = _load_pitcher(conn, game.get("home_starter_id"), game_date)
        away_p_stats = _load_pitcher(conn, game.get("away_starter_id"), game_date)

        # Load team batting
        home_bat = _load_batting(conn, game["home_team_id"], game_date)
        away_bat = _load_batting(conn, game["away_team_id"], game_date)

        # Load bullpen (use team-level for now)
        home_bp = _load_bullpen(conn, game["home_team_id"], game_date)
        away_bp = _load_bullpen(conn, game["away_team_id"], game_date)

        # Load weather
        weather = _load_weather(conn, gid)

        # Load park factor
        park = conn.execute("SELECT park_factor_runs FROM teams WHERE team_id = ?", (game["home_team_id"],)).fetchone()

        # Compute real games played this season (home + away) from schedule table
        # so the early-season discount in scorer.py reflects actual sample size.
        season_year = game_date[:4]
        games_played_row = conn.execute(
            """SELECT COUNT(*) as cnt FROM games
               WHERE (home_team_id = ? OR away_team_id = ?)
                 AND game_date >= ? AND game_date < ?
                 AND status IN ('Final','Game Over','final','game over')""",
            (game["home_team_id"], game["home_team_id"],
             f"{season_year}-01-01", game_date)
        ).fetchone()
        db_games_played = (games_played_row["cnt"] if games_played_row else 0) or 0

        # When the schedule table isn't backfilled, estimate from calendar.
        # MLB season typically starts March 27-28; each team plays ~162/26 weeks ≈ 6.2/week.
        try:
            from datetime import date as _date
            gd = _date.fromisoformat(game_date)
            opening_day = _date(int(season_year), 3, 27)
            cal_days = max(0, (gd - opening_day).days)
            cal_estimate = int(cal_days * 162 / 183)  # 162 games over 183-day season
        except Exception:
            cal_estimate = 0

        team_games_played = max(db_games_played, cal_estimate)

        game_data = {
            "park_factor_runs": park["park_factor_runs"] if park else 1.0,
            "team_games_played": team_games_played,
        }

        # Get team names for display
        home_team = conn.execute("SELECT abbreviation, name FROM teams WHERE team_id = ?", (game["home_team_id"],)).fetchone()
        away_team = conn.execute("SELECT abbreviation, name FROM teams WHERE team_id = ?", (game["away_team_id"],)).fetchone()

        home_abbr = home_team["abbreviation"] if home_team else "HOME"
        away_abbr = away_team["abbreviation"] if away_team else "AWAY"
        game_label = f"{away_abbr} @ {home_abbr}"

        # Load new data sources
        umpire = None
        try:
            ump_row = conn.execute("SELECT * FROM umpires WHERE game_id = ?", (gid,)).fetchone()
            if ump_row:
                umpire = dict(ump_row)
        except Exception:
            pass

        home_streaks = None
        away_streaks = None
        try:
            home_streaks = fetch_team_streaks(game["home_team_id"], game_date)
        except Exception:
            pass
        try:
            away_streaks = fetch_team_streaks(game["away_team_id"], game_date)
        except Exception:
            pass

        # Three SEPARATE situational signals — each gets its own kwarg into
        # build_feature_vector so they don't shadow each other and bugs like
        # "both-team series fatigue cancels out" become impossible to hide.

        # 1) Recency: weighted-batting RPG delta vs season average,
        #    handedness-aware so a team's recent vs-RHP form is scored
        #    against tonight's RHP starter (and vice versa).
        home_recency_adj = 0.0
        away_recency_adj = 0.0
        try:
            away_throws = (away_p_stats.get("throws") or "").upper() if away_p_stats else None
            home_throws = (home_p_stats.get("throws") or "").upper() if home_p_stats else None
            home_recency_adj = get_batting_adjustment(
                game["home_team_id"], game_date,
                opp_throws=away_throws if away_throws in ("L", "R") else None,
            )
            away_recency_adj = get_batting_adjustment(
                game["away_team_id"], game_date,
                opp_throws=home_throws if home_throws in ("L", "R") else None,
            )
        except Exception:
            pass

        # 2) Platoon: offense vs opposing pitcher's throwing hand
        home_platoon_adj = 0.0
        away_platoon_adj = 0.0
        try:
            away_pitcher_throws = away_p_stats.get("throws", "R")
            home_pitcher_throws = home_p_stats.get("throws", "R")
            home_platoon_adj = get_platoon_adjustment(game["home_team_id"], away_pitcher_throws, game_date)
            away_platoon_adj = get_platoon_adjustment(game["away_team_id"], home_pitcher_throws, game_date)
        except Exception:
            pass

        # 3) Fatigue: travel / rest / timezone
        home_fatigue_adj = 0.0
        away_fatigue_adj = 0.0
        try:
            home_rest = get_rest_factor(game["home_team_id"], game_date, game.get("game_time"))
            if home_rest:
                home_fatigue_adj = home_rest.get("fatigue_adjustment", 0.0) or 0.0
        except Exception:
            pass
        try:
            away_rest = get_rest_factor(game["away_team_id"], game_date, game.get("game_time"))
            if away_rest:
                away_fatigue_adj = away_rest.get("fatigue_adjustment", 0.0) or 0.0
        except Exception:
            pass

        # Catcher framing adjustment — its own pitching sub-factor (no longer
        # folded into platoon, which is a batter-vs-hand concept and was muddling
        # both signals).
        home_framing_adj = 0.0
        away_framing_adj = 0.0
        try:
            home_framing_adj = get_catcher_adjustment(gid, game["home_team_id"])
            away_framing_adj = get_catcher_adjustment(gid, game["away_team_id"])
        except Exception:
            pass

        # Check lineup confirmation
        home_lineup_confirmed = False
        away_lineup_confirmed = False
        try:
            lineup_count = conn.execute(
                "SELECT COUNT(*) as cnt FROM lineups WHERE game_id = ? AND team_id = ?",
                (gid, game["home_team_id"])
            ).fetchone()
            home_lineup_confirmed = (lineup_count["cnt"] if lineup_count else 0) >= 9
            lineup_count = conn.execute(
                "SELECT COUNT(*) as cnt FROM lineups WHERE game_id = ? AND team_id = ?",
                (gid, game["away_team_id"])
            ).fetchone()
            away_lineup_confirmed = (lineup_count["cnt"] if lineup_count else 0) >= 9
        except Exception:
            pass

        # Series position — G3+ means depleted bullpens. Now applied
        # asymmetrically inside features.py (home only — away travel is
        # already in fatigue_adj) so it actually moves the prediction.
        series_pos = _get_series_position(conn, game["home_team_id"], game["away_team_id"], game_date)
        game_data["series_position"] = series_pos

        # Build features and score with all new data
        features = build_feature_vector(
            game_data, home_p_stats, away_p_stats,
            home_bat, away_bat, home_bp, away_bp, weather,
            umpire=umpire,
            home_streaks=home_streaks,
            away_streaks=away_streaks,
            home_platoon_adj=home_platoon_adj,
            away_platoon_adj=away_platoon_adj,
            home_lineup_confirmed=home_lineup_confirmed,
            away_lineup_confirmed=away_lineup_confirmed,
            home_framing_adj=home_framing_adj,
            away_framing_adj=away_framing_adj,
            home_fatigue_adj=home_fatigue_adj,
            away_fatigue_adj=away_fatigue_adj,
            home_recency_adj=home_recency_adj,
            away_recency_adj=away_recency_adj,
            home_series_pos=series_pos,
            away_series_pos=1,
        )
        prediction = score_game(features)

        # Store prediction
        conn.execute(
            "INSERT OR REPLACE INTO predictions (game_id, game_date, model_version, home_win_prob, away_win_prob, predicted_total, confidence, features_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (gid, game_date, MODEL_VERSION, prediction["home_win_prob"], prediction["away_win_prob"],
             prediction["predicted_total"], prediction["confidence"], json.dumps(features)),
        )

        # Flush prediction write so generate_synthetic_odds (which opens its own
        # connection) doesn't hit a locked DB.
        conn.commit()

        # Load real-book odds. Synthetic odds (book='synthetic') are derived
        # from the model itself, so any "edge" against them is non-informative
        # by construction — they must NEVER reach pick generation. We don't
        # call generate_synthetic_odds in the betting path at all anymore;
        # if no real book has posted, no pick fires for this game.
        odds_rows = conn.execute(
            "SELECT * FROM odds WHERE game_id = ? AND book != 'synthetic'",
            (gid,),
        ).fetchall()
        if not odds_rows:
            print(f"  [{game_label}] No real-book odds available — skipping pick generation")
            # We still store the prediction (above) so the game appears in
            # game_reviews, but no picks are generated.
            all_game_reviews.append({
                "game": game_label,
                "time": game.get("game_time", ""),
                "home_abbr": home_abbr,
                "away_abbr": away_abbr,
                "home_win_prob": round(prediction["home_win_prob"], 3),
                "away_win_prob": round(prediction["away_win_prob"], 3),
                "confidence": prediction["confidence"],
                "predicted_total": round(prediction.get("predicted_total", 0), 1),
                "grade": 0.0,
                "top_factors": prediction.get("top_factors", [])[:4],
                "reasoning": "No real-book odds available — pick gated for safety.",
                "active_picks": [],
            })
            continue

        # Check line movement for sharp signals
        line_movement = None
        try:
            line_movement = detect_line_movement(gid)
        except Exception:
            pass

        # Find edges and build picks
        picks = _build_game_picks(
            game, prediction, [dict(r) for r in odds_rows],
            home_abbr, away_abbr, game_label,
            bankroll, uv, features,
            min_edge=effective_min_edge
        )

        # Add sharp money signal to reasoning if detected
        if line_movement and line_movement.get("has_sharp_signal"):
            for pick in picks:
                pick["reasoning"] = f"SHARP MONEY: {line_movement.get('summary', '')}. " + pick.get("reasoning", "")

        all_picks.extend(picks)

        # Find F5 (first 5 innings) picks — isolates starter matchup
        try:
            f5_picks = find_f5_picks(features, [dict(r) for r in odds_rows], game_label, game, uv)
            all_picks.extend(f5_picks)
        except Exception:
            pass

        # Find alternate run line picks (-2.5 blowout, +1.5 safety)
        try:
            alt_picks = find_alt_line_picks(features, prediction, [dict(r) for r in odds_rows], home_abbr, away_abbr, game_label, game, uv)
            all_picks.extend(alt_picks)
        except Exception:
            pass

        # Build game review for every game regardless of picks.
        # Grade reflects what the model actually played, not its hypothetical confidence —
        # otherwise a high-conf game that failed every bet-type gate appears as a "4u game"
        # with no pick, which mis-sells the model's read.
        conf = prediction["confidence"]
        if not picks:
            grade = 0.0
        else:
            grade = max(p.get("units", 0) for p in picks)
        rev_factors = prediction.get("top_factors", [])
        rev_parts = [f["label"] for f in rev_factors[:3]]
        rev_reasoning = ". ".join(rev_parts) + "." if rev_parts else (
            f"{home_abbr} {prediction['home_win_prob']:.0%} vs {away_abbr} {prediction['away_win_prob']:.0%}. "
            f"Predicted total: {prediction.get('predicted_total', 0):.1f}."
        )
        series_pos = game_data.get("series_position", 1)
        if series_pos >= 3:
            rev_reasoning += f" [G{series_pos} of series — bullpen fatigue factor applied]"
        all_game_reviews.append({
            "game": game_label,
            "time": game.get("game_time", ""),
            "home_abbr": home_abbr,
            "away_abbr": away_abbr,
            "home_win_prob": round(prediction["home_win_prob"], 3),
            "away_win_prob": round(prediction["away_win_prob"], 3),
            "confidence": conf,
            "predicted_total": round(prediction.get("predicted_total", 0), 1),
            "grade": grade,
            "top_factors": rev_factors[:4],
            "reasoning": rev_reasoning,
            "active_picks": [p["side"] for p in picks],
        })

        if picks:
            fav = "Home" if prediction["home_win_prob"] > 0.5 else "Away"
            prob = max(prediction["home_win_prob"], prediction["away_win_prob"])
            print(f"  {game_label:14s} | {fav} {prob:.0%} (conf {prediction['confidence']}) | {len(picks)} pick(s)")

    conn.commit()
    conn.close()

    # Apply CLV-based stake multipliers per bet_type before enforcing limits.
    # Multipliers were computed at start of run from get_clv_summary(); this
    # is what closes the loop on "the model spends more on bet types it's
    # historically beating the close on, less on the ones it isn't."
    for pick in all_picks:
        bt = pick.get("bet_type")
        mult = clv_multipliers.get(bt, 1.0)
        if mult != 1.0:
            pick["stake"] = round(pick["stake"] * mult, 2)
            pick["clv_multiplier"] = mult
            # Re-cap at MAX_SINGLE_BET so an aggressive 1.5× multiplier
            # doesn't blow past the per-bet cap.
            from config import MAX_SINGLE_BET as _MSB
            pick["stake"] = min(pick["stake"], _MSB)
            # Recompute payout
            pick["potential_payout"] = calculate_potential_payout(pick["stake"], pick["odds"])

    # Step 3: Enforce daily limits
    approved = enforce_limits(all_picks, limits)
    approved.sort(key=lambda p: (-p.get("units", 1), -p.get("edge_pct", 0)))

    # Step 3b: Parlays disabled — at retail juice (-110 typical) the house
    # edge compounds across legs to ~25-35% on a 4-leg ML parlay, and the
    # combiner ignored correlation (same-day legs are positively correlated
    # through league-wide variance, so combined prob is LOWER than the
    # naive product, not higher). Even with 1u stakes these were the
    # worst-EV picks on the card. (audit I3)
    #
    # If you want them back later as "fun-only" entertainment lines, build
    # them but mark fun_only=True and exclude from EV/Kelly/CLV tracking.
    parlays = []

    # Step 4: Store picks
    conn = sqlite3.connect(DB_PATH)
    for pick in approved:
        conn.execute(
            "INSERT INTO picks (game_id, game_date, bet_type, side, odds, units, unit_value, stake, potential_payout, risk_rating, edge_pct, confidence, reasoning, mode) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (pick["game_id"], game_date, pick["bet_type"], pick["side"], pick["odds"],
             pick["units"], uv, pick["stake"], pick["potential_payout"], pick["risk_rating"],
             pick.get("edge_pct", 0), pick.get("confidence", 0), pick.get("reasoning", ""), MODE),
        )
    conn.commit()
    conn.close()

    # Step 5: Build card
    card = build_card(game_date, approved, bankroll, limits, all_game_reviews)
    record_daily(game_date, approved, bankroll, MODE)

    # Print summary
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"DAILY CARD: {card['headline']}")
    print(f"{'='*60}")
    for p in card["picks"]:
        tag = f" [{p['tag']}]" if p.get("tag") else ""
        print(f"  #{p['rank']} {p['game']:14s} | {p['bet_type']:12s} {p['side']:10s} ({p['odds']}) | {p['units']}u {p['stake']}{tag}")
        print(f"     Conf: {p['confidence']} | Edge: {p['edge']} | Risk: {p['risk_label']}")
        if p.get("reasoning"):
            print(f"     {p['reasoning'][:120]}")
    for p in card.get("parlays", []):
        print(f"\n  PARLAY ({p['odds']}): {p.get('stake', '?')}")
        for leg in p.get("legs", []):
            print(f"    - {leg}")
    print(f"\nTotal: {card['summary']['total_picks']} picks | {card['summary']['total_units']}u | {card['summary']['total_stake']} staked")
    print(f"Mode: {MODE} | Generated in {elapsed:.1f}s")

    # Step 6: Send notifications (Telegram + Twilio)
    try:
        notify_result = send_all(card)
        if notify_result.get("telegram"):
            print("  Telegram notification sent")
        if notify_result.get("sms"):
            print("  SMS notification sent")
    except Exception as e:
        print(f"  Notification error: {e}")

    return card


def _load_pitcher(conn, player_id, game_date):
    """Load pitcher stats from DB, return dict or defaults."""
    if not player_id:
        return {}
    row = conn.execute(
        "SELECT * FROM pitcher_stats WHERE player_id = ? ORDER BY stat_date DESC LIMIT 1",
        (player_id,)
    ).fetchone()
    return dict(row) if row else {}

def _load_batting(conn, team_id, game_date):
    """Load team batting stats from DB."""
    row = conn.execute(
        "SELECT * FROM team_batting WHERE team_id = ? ORDER BY stat_date DESC LIMIT 1",
        (team_id,)
    ).fetchone()
    return dict(row) if row else {"runs_per_game": 4.3}

def _load_bullpen(conn, team_id, game_date):
    """Load team bullpen stats. Placeholder until we have bullpen data."""
    row = conn.execute(
        "SELECT * FROM team_bullpen WHERE team_id = ? ORDER BY stat_date DESC LIMIT 1",
        (team_id,)
    ).fetchone()
    return dict(row) if row else {"era": 4.0}

def _load_weather(conn, game_id):
    """Load weather for a game."""
    row = conn.execute("SELECT * FROM weather WHERE game_id = ? ORDER BY pulled_at DESC LIMIT 1", (game_id,)).fetchone()
    if row:
        return dict(row)
    return {"dome": 0, "temp_f": 72, "wind_mph": 0, "wind_dir": "calm", "humidity_pct": 50}


def _get_series_position(conn, home_team_id, away_team_id, game_date):
    """Return how many consecutive days these teams have played heading into today (1–4)."""
    from datetime import date as _date, timedelta
    rows = conn.execute(
        """SELECT game_date FROM games
           WHERE ((home_team_id=? AND away_team_id=?) OR (home_team_id=? AND away_team_id=?))
             AND game_date < ?
           ORDER BY game_date DESC LIMIT 3""",
        (home_team_id, away_team_id, away_team_id, home_team_id, game_date)
    ).fetchall()
    gd = _date.fromisoformat(game_date)
    position = 1
    for i, row in enumerate(rows):
        prev = _date.fromisoformat(row[0])
        if (gd - prev).days == (i + 1):
            position += 1
        else:
            break
    return min(position, 4)


def _build_game_picks(game, prediction, odds_rows, home_abbr, away_abbr, game_label, bankroll, uv, features, min_edge=None):
    """Build picks for a single game based on prediction and odds."""
    picks = []
    if min_edge is None:
        min_edge = MIN_EDGE_PCT
    conf = prediction["confidence"]

    if conf < MIN_CONFIDENCE:
        return []

    # Determine favored side
    if prediction["home_win_prob"] >= 0.5:
        fav_abbr, dog_abbr = home_abbr, away_abbr
        fav_prob = prediction["home_win_prob"]
    else:
        fav_abbr, dog_abbr = away_abbr, home_abbr
        fav_prob = prediction["away_win_prob"]

    # Find moneyline odds for favorite
    fav_ml_odds = None
    for o in odds_rows:
        if o["market"] == "h2h" and fav_abbr in o["outcome"]:
            fav_ml_odds = o["price"]
            break

    if fav_ml_odds is None:
        # Default synthetic
        fav_ml_odds = implied_to_american(fav_prob + 0.02)

    # Build reasoning strings (used for both ML and run-line picks)
    factors = prediction.get("top_factors", [])
    reasoning_parts = [f["label"] for f in factors[:3]]
    reasoning = ". ".join(reasoning_parts) + "." if reasoning_parts else ""

    # Check moneyline edge.
    # Heavy chalk (-200 to -300): allow, but cap at 1u so a single loss doesn't blow up the day.
    # Beyond -300 the payout math is too punishing — defer to RL/F5/alt entirely.
    edge = find_edge(fav_prob, fav_ml_odds)

    if edge["is_playable"] and fav_ml_odds > -300:
        if fav_ml_odds <= -200:
            units = 1.0  # heavy chalk: real edge but bad payout — fixed 1u
        else:
            units = confidence_to_units(conf, edge["edge_pct"])
        stake = round(units * uv, 2)
        stake = min(stake, 25.0)
        payout = calculate_potential_payout(stake, fav_ml_odds)

        pick = {
            "game_id": game["game_id"],
            "game": game_label,
            "game_time": game.get("game_time", ""),
            "bet_type": "moneyline",
            "side": f"{fav_abbr} ML",
            "odds": fav_ml_odds,
            "units": units,
            "stake": stake,
            "potential_payout": payout,
            "confidence": conf,
            "edge_pct": edge["edge_pct"],
            "reasoning": reasoning,
            "top_factors": factors[:4],
        }
        pick["risk_rating"] = rate_risk(pick)
        pick["risk_label"] = risk_label(pick["risk_rating"])
        picks.append(pick)
    elif edge["is_playable"]:
        print(f"  [{game_label}] Skipping ML at {fav_ml_odds} (worse than -300) — deferring to RL/F5/alt")

    # Check run line -1.5 — primary bet type for favorites
    # When ML is -200+, RL is where the value is (better payout at -110 to +130)
    pitching_delta = abs(features.get("pitching_composite_delta", 0))  # abs — works for home or away favorites
    ml_was_skipped = edge["is_playable"] and fav_ml_odds <= -300
    if (pitching_delta > 0.5 and fav_prob >= 0.58) or (ml_was_skipped and fav_prob >= 0.60):
        # Find run line odds — match by point=-1.5 and check both abbreviation and full team name
        rl_odds = None
        for o in odds_rows:
            if o["market"] == "spreads" and o.get("point") == -1.5:
                outcome = o.get("outcome", "")
                if fav_abbr in outcome or fav_abbr.lower() in outcome.lower():
                    rl_odds = o["price"]
                    break
        # Fallback: the favorite's -1.5 might be stored with point=+1.5 under their name
        # (some books record the favorite as +1.5 on the opposite side)
        # Just find whichever spread entry has the negative price (favorite side)
        if rl_odds is None:
            for o in odds_rows:
                if o["market"] == "spreads" and o["price"] < 0:
                    rl_odds = o["price"]
                    break
        # Last resort: default -110
        if rl_odds is None:
            rl_odds = -110
        if rl_odds is None:
            rl_odds = fav_ml_odds + 80  # approximate: ML -150 → RL +130

        # Run-line cover probability scales with favorite strength: heavier favorites
        # cover -1.5 a higher fraction of the time. Empirical MLB calibration
        # (rough): cover_rate ≈ 0.85 * fav_prob - 0.18, floored at 15%.
        # At fav_prob=0.55 → 0.29; 0.65 → 0.37; 0.75 → 0.46. Replaces the prior
        # one-size-fits-all 0.65 multiplier which over-credited marginal favorites.
        rl_cover_prob = max(0.15, fav_prob * 0.85 - 0.18)
        rl_edge = find_edge(rl_cover_prob, rl_odds)
        if rl_edge["is_playable"]:
            rl_units = confidence_to_units(max(55, conf - 5), rl_edge["edge_pct"])
            rl_stake = round(rl_units * uv, 2)
            rl_payout = calculate_potential_payout(rl_stake, rl_odds)

            rl_pick = {
                "game_id": game["game_id"],
                "game": game_label,
                "game_time": game.get("game_time", ""),
                "bet_type": "run_line",
                "side": f"{fav_abbr} -1.5",
                "odds": rl_odds,
                "units": rl_units,
                "stake": rl_stake,
                "potential_payout": rl_payout,
                "confidence": conf - 5,
                "edge_pct": rl_edge["edge_pct"],
                "reasoning": f"PITCHING MISMATCH: {pitching_delta:.1f}σ advantage. " + reasoning,
                "top_factors": factors[:4],
                "tag": "MISMATCH ALERT",
            }
            rl_pick["risk_rating"] = rate_risk(rl_pick)
            rl_pick["risk_label"] = risk_label(rl_pick["risk_rating"])
            picks.append(rl_pick)

    # Check totals
    book_total = None
    total_odds = -110
    for o in odds_rows:
        if o["market"] == "totals" and o.get("point"):
            book_total = o["point"]
            total_odds = o["price"]
            break

    if book_total:
        predicted = prediction["predicted_total"]
        diff = predicted - book_total
        if abs(diff) >= 1.0:
            import math
            side = "Over" if diff > 0 else "Under"
            # Probability-based edge: MLB total runs std dev ~3.5
            sigma = 3.5
            z = abs(diff) / sigma
            cover_prob = 0.5 * (1 + math.erf(z / math.sqrt(2)))
            total_edge = cover_prob - american_to_implied(total_odds)
            if total_edge >= min_edge:
                t_units = 1.0  # conservative on totals
                t_stake = round(t_units * uv, 2)
                t_payout = calculate_potential_payout(t_stake, total_odds)

                t_pick = {
                    "game_id": game["game_id"],
                    "game": game_label,
                    "game_time": game.get("game_time", ""),
                    "bet_type": "total",
                    "side": f"{side} {book_total}",
                    "odds": total_odds,
                    "units": t_units,
                    "stake": t_stake,
                    "potential_payout": t_payout,
                    "confidence": min(conf, 65),
                    "edge_pct": total_edge,
                    "reasoning": f"Model predicts {predicted:.1f} total vs book {book_total}. {'+' if diff > 0 else ''}{diff:.1f} run difference.",
                }
                t_pick["risk_rating"] = rate_risk(t_pick)
                t_pick["risk_label"] = risk_label(t_pick["risk_rating"])
                picks.append(t_pick)

    return picks


if __name__ == "__main__":
    import sys
    d = sys.argv[1] if len(sys.argv) > 1 else None
    run(d)
