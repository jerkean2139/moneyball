#!/usr/bin/env python3
"""Moneyball AI — NBA Daily Pipeline
Runs at 11:00 AM ET (15:00 UTC). Collects NBA data, scores games, builds betting card.
"""
import sys, os, json, sqlite3, time
from datetime import date, datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(__file__))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

from config import DB_PATH, MODE
from nba.db_init import init_nba_tables
from nba.config import (
    MIN_CONFIDENCE, MIN_EDGE_PCT, MIN_SPREAD_DIFF, MIN_TOTAL_DIFF,
    SPREAD_BET, TOTAL_BET, ML_BET, NBA_MODEL_VERSION, MAX_DAILY_NBA_PICKS
)
from nba.data.nba_client import (
    fetch_nba_schedule, load_nba_team_stats, fetch_nba_team_stats, get_rest_days, seed_nba_teams
)
from nba.data.nba_odds import fetch_nba_odds, match_odds_to_game, get_book_spread, get_book_total
from nba.model.nba_scorer import score_nba_game, find_spread_edge, find_total_edge
from strategy.kelly import confidence_to_units, calculate_potential_payout
from strategy.risk import rate_risk, risk_label
from strategy.bankroll import get_current_bankroll
from config import unit_value as _unit_value


ET = timezone(timedelta(hours=-4))


def _fmt_et(iso: str) -> str:
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(ET)
        return dt.strftime("%-I:%M %p ET")
    except Exception:
        return ""


def _send_nba_card(card: dict) -> None:
    """Send NBA card to Telegram (private + channel)."""
    try:
        import requests as _req
        token = os.environ.get("TELEGRAM_BOT_TOKEN")
        chat  = os.environ.get("TELEGRAM_CHAT_ID")
        chan  = os.environ.get("TELEGRAM_CHANNEL_ID")
        if not token or not chat:
            return

        text = _format_nba_card(card, show_bankroll=True)
        for cid in [c for c in [chat, chan] if c]:
            show_br = (cid == chat)
            t = _format_nba_card(card, show_bankroll=show_br)
            _req.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": cid, "text": t, "parse_mode": "HTML",
                      "disable_web_page_preview": True},
                timeout=15,
            )
    except Exception as exc:
        print(f"[nba] Telegram error: {exc}")


def _format_nba_card(card: dict, show_bankroll: bool = False) -> str:
    SEP   = "━━━━━━━━━━━━━━━━━━━━"
    picks = card.get("picks", [])
    date_str = card.get("date", "Unknown")

    lines = [
        f"🏀 <b>MONEYBALL NBA — {date_str}</b>",
        f"🔮 NBA Daily Card",
        "",
    ]

    if not picks:
        lines.append("😴 No NBA plays today. Model found no edges above threshold.")
        reviewed = card.get("games_reviewed", [])
        if reviewed:
            top = sorted(reviewed, key=lambda g: g.get("confidence", 0), reverse=True)[:5]
            lines.append("<b>Top games by model confidence:</b>")
            for g in top:
                gt = _fmt_et(g.get("game_time", ""))
                lines.append(
                    f"  {g.get('game','')} {gt}  —  {g.get('confidence',0)}% conf  "
                    f"|  {g.get('away_abbr','')} {round(g.get('away_win_prob',0.5)*100)}%  "
                    f"vs  {g.get('home_abbr','')} {round(g.get('home_win_prob',0.5)*100)}%"
                )
        return "\n".join(lines)

    for i, p in enumerate(picks, 1):
        conf   = p.get("confidence", 0)
        conf_e = "💎" if conf >= 80 else ("🔥🔥" if conf >= 70 else "🔥")
        gt     = _fmt_et(p.get("game_time", ""))
        lines += [
            SEP,
            f"{conf_e} <b>NBA #{i}  ·  {p.get('game','')}{'  🕐 ' + gt if gt else ''}</b>",
            f"📌 <b>{p.get('side','')}</b>  ({p.get('odds','')}{'  ·  ' + p.get('bet_type','') if p.get('bet_type') else ''})",
            f"🎯 {conf}% conf  |  ⚡ {p.get('edge','?')} edge",
            f"💰 {p.get('units',1)}u  ·  {p.get('stake','$5.00')}  →  <b>{p.get('payout','?')}</b>",
        ]
        if p.get("reasoning"):
            lines.append(f"<i>{p['reasoning'][:120]}</i>")
        lines.append("")

    total_picks  = len(picks)
    total_staked = sum(float(str(p.get("stake","$0")).replace("$","")) for p in picks)
    lines += [
        SEP,
        f"📊 <b>{total_picks} NBA picks  ·  ${total_staked:.2f} staked</b>",
    ]
    if show_bankroll:
        br = card.get("bankroll", {})
        if br.get("current"):
            lines.append(f"💰 <b>Bankroll: ${br['current']:.2f}</b>  ·  {br.get('mode','paper')} mode")

    return "\n".join(lines)


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run(game_date: str = None):
    if not game_date:
        game_date = date.today().isoformat()

    start = time.time()
    print(f"\n{'='*60}")
    print(f"MONEYBALL NBA — {game_date}")
    print(f"{'='*60}\n")

    init_nba_tables()
    seed_nba_teams()

    # Fetch today's schedule
    games = fetch_nba_schedule(game_date)
    if not games:
        print("[nba] No NBA games today.")
        return None

    # Fetch team stats (today or most recent available)
    try:
        team_stats = fetch_nba_team_stats(game_date)
    except Exception as exc:
        print(f"[nba] Stats fetch error: {exc} — using cached")
        team_stats = load_nba_team_stats(game_date)

    if not team_stats:
        print("[nba] No team stats available — aborting")
        return None

    # Fetch real NBA odds
    all_odds = fetch_nba_odds()

    bankroll = get_current_bankroll()
    uv = _unit_value(bankroll)
    print(f"Bankroll: ${bankroll:.2f} | Unit: ${uv:.2f}")

    all_picks      = []
    all_game_reviews = []
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    for game in games:
        if (game.get("status") or "").lower() in ("final", "game over"):
            continue

        home_id = game["home_team_id"]
        away_id = game["away_team_id"]
        home_s  = team_stats.get(home_id, {})
        away_s  = team_stats.get(away_id, {})

        if not home_s or not away_s:
            print(f"  Skipping {game.get('home_abbr','?')} — missing stats")
            continue

        home_rest = get_rest_days(home_id, game_date)
        away_rest = get_rest_days(away_id, game_date)
        is_neutral = game.get("series_game", 0) == 0 and False  # only neutral for real neutral sites

        # Get games played count (use home team W+L)
        games_played = home_s.get("w", 0) + home_s.get("l", 0)

        prediction = score_nba_game(
            home_stats=home_s,
            away_stats=away_s,
            home_rest=home_rest,
            away_rest=away_rest,
            is_neutral=is_neutral,
            games_played=max(games_played, 1),
        )

        # Store prediction
        conn.execute(
            """INSERT OR REPLACE INTO nba_predictions
               (game_id,game_date,model_version,predicted_spread,predicted_total,
                home_win_prob,confidence,features_json)
               VALUES (?,?,?,?,?,?,?,?)""",
            (game["game_id"], game_date, NBA_MODEL_VERSION,
             prediction["predicted_spread"], prediction["predicted_total"],
             prediction["home_win_prob"], prediction["confidence"],
             json.dumps(prediction.get("adjustments", {}))),
        )
        conn.commit()

        home_abbr = game.get("home_abbr", "HOME")
        away_abbr = game.get("away_abbr", "AWAY")
        game_label = f"{away_abbr} @ {home_abbr}"
        conf = prediction["confidence"]

        if conf < MIN_CONFIDENCE:
            all_game_reviews.append(_make_review(game, prediction, game_label, []))
            continue

        # Match odds
        game_odds = match_odds_to_game(all_odds, game)
        book_spread, spread_odds = get_book_spread(game_odds, home_abbr)
        book_total,  total_odds  = get_book_total(game_odds)

        game_picks = []

        # Check spread
        if book_spread is not None:
            spread_result = find_spread_edge(
                prediction["predicted_spread"], book_spread, spread_odds
            )
            if spread_result["has_edge"] and abs(prediction["predicted_spread"] - book_spread) >= MIN_SPREAD_DIFF:
                side_str = (
                    f"{home_abbr} {book_spread:+.1f}" if spread_result["side"] == "home"
                    else f"{away_abbr} {-book_spread:+.1f}"
                )
                units  = confidence_to_units(conf)
                stake  = round(units * uv, 2)
                payout = calculate_potential_payout(stake, spread_odds)
                factors = prediction.get("top_factors", [])
                reasoning = ". ".join(f["label"] for f in factors[:3])

                game_picks.append({
                    "game_id":    game["game_id"],
                    "game":       game_label,
                    "game_time":  game.get("game_time", ""),
                    "bet_type":   SPREAD_BET,
                    "side":       side_str,
                    "odds":       spread_odds,
                    "units":      units,
                    "stake":      stake,
                    "potential_payout": payout,
                    "confidence": conf,
                    "edge_pct":   spread_result["edge_pct"],
                    "reasoning":  f"Spread edge: model {prediction['predicted_spread']:+.1f} vs book {book_spread:+.1f}. {reasoning}",
                    "risk_label": "Standard",
                    "risk_rating": 3,
                    "sport":      "nba",
                })

        # Check total
        if book_total is not None:
            total_result = find_total_edge(
                prediction["predicted_total"], book_total, total_odds
            )
            if total_result["has_edge"] and abs(prediction["predicted_total"] - book_total) >= MIN_TOTAL_DIFF:
                side_str = f"{total_result['side']} {book_total}"
                stake  = round(1.0 * uv, 2)
                payout = calculate_potential_payout(stake, total_odds)

                game_picks.append({
                    "game_id":    game["game_id"],
                    "game":       game_label,
                    "game_time":  game.get("game_time", ""),
                    "bet_type":   TOTAL_BET,
                    "side":       side_str,
                    "odds":       total_odds,
                    "units":      1.0,
                    "stake":      stake,
                    "potential_payout": payout,
                    "confidence": min(conf, 65),
                    "edge_pct":   total_result["edge_pct"],
                    "reasoning":  f"Model total {prediction['predicted_total']:.1f} vs book {book_total} ({total_result['side']}).",
                    "risk_label": "Standard",
                    "risk_rating": 3,
                    "sport":      "nba",
                })

        all_picks.extend(game_picks)
        all_game_reviews.append(_make_review(game, prediction, game_label, game_picks))

        if game_picks:
            spread_str = f"{prediction['predicted_spread']:+.1f}"
            print(f"  {game_label:16s} | model spread {spread_str} | conf {conf} | {len(game_picks)} pick(s)")

    conn.close()

    # Sort by edge and cap
    all_picks.sort(key=lambda p: (-p.get("units",1), -p.get("edge_pct",0)))
    approved = all_picks[:MAX_DAILY_NBA_PICKS]

    # Store in picks table
    conn = sqlite3.connect(DB_PATH)
    for pick in approved:
        conn.execute(
            """INSERT INTO picks
               (game_id,game_date,bet_type,side,odds,units,unit_value,stake,
                potential_payout,risk_rating,edge_pct,confidence,reasoning,mode,sport)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (pick["game_id"], game_date, pick["bet_type"], pick["side"], pick["odds"],
             pick["units"], uv, pick["stake"], pick["potential_payout"],
             pick.get("risk_rating", 3), pick.get("edge_pct", 0),
             pick.get("confidence", 0), pick.get("reasoning", ""), MODE, "nba"),
        )
    conn.commit()
    conn.close()

    # Build card
    card = {
        "date":          game_date,
        "sport":         "nba",
        "mode":          MODE,
        "generated_at":  datetime.now().isoformat(),
        "bankroll":      {"current": bankroll, "mode": MODE},
        "picks":         [_fmt_pick(p, i+1) for i, p in enumerate(approved)],
        "games_reviewed": all_game_reviews,
        "summary":       {
            "total_picks": len(approved),
            "total_stake": f"${sum(p['stake'] for p in approved):.2f}",
        },
    }

    elapsed = time.time() - start
    print(f"\nNBA CARD: {len(approved)} picks | ${sum(p['stake'] for p in approved):.2f} staked | {elapsed:.1f}s")
    for p in card["picks"]:
        print(f"  {p['game']:16s} | {p['bet_type']:12s} {p['side']} ({p['odds']}) | {p['confidence']}% | {p['edge']}")

    _send_nba_card(card)
    return card


def _make_review(game: dict, pred: dict, label: str, picks: list) -> dict:
    return {
        "game":          label,
        "game_time":     game.get("game_time", ""),
        "home_abbr":     game.get("home_abbr", ""),
        "away_abbr":     game.get("away_abbr", ""),
        "home_win_prob": round(pred["home_win_prob"], 3),
        "away_win_prob": round(pred["away_win_prob"], 3),
        "confidence":    pred["confidence"],
        "predicted_spread": pred["predicted_spread"],
        "predicted_total":  pred["predicted_total"],
        "active_picks":  [p["side"] for p in picks],
        "top_factors":   pred.get("top_factors", []),
    }


def _fmt_pick(pick: dict, rank: int) -> dict:
    return {
        "rank":       rank,
        "game":       pick["game"],
        "game_time":  pick["game_time"],
        "bet_type":   pick["bet_type"].replace("nba_", "").title(),
        "side":       pick["side"],
        "odds":       f"{pick['odds']:+d}",
        "units":      pick["units"],
        "stake":      f"${pick['stake']:.2f}",
        "payout":     f"${pick['potential_payout']:.2f}",
        "confidence": pick["confidence"],
        "edge":       f"{pick['edge_pct']:.1%}",
        "reasoning":  pick.get("reasoning", ""),
    }


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else None
    run(d)
