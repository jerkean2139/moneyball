#!/usr/bin/env python3
"""Moneyball AI — Settlement
Runs at 1:00 AM. Settles yesterday's picks against final scores.
"""
import sys, os, sqlite3
from datetime import date, timedelta, datetime
sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

from config import DB_PATH, MODE
from data.mlb_client import fetch_game_results, fetch_pitcher_boxscore_stats, fetch_f5_scores
from data.clv_tracker import record_clv
from notifications import send_results_briefing

def settle(game_date: str = None):
    if not game_date:
        game_date = (date.today() - timedelta(days=1)).isoformat()

    print(f"\n{'='*60}")
    print(f"MONEYBALL AI — Settlement for {game_date}")
    print(f"{'='*60}\n")

    # Step 1: Fetch final scores
    results = fetch_game_results(game_date)
    print(f"[settle] {len(results)} final games found")

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    # Build game results lookup
    game_scores = {}
    for r in results:
        game_scores[r["game_id"]] = r

    # Step 2: Settle each pending pick
    pending = conn.execute(
        "SELECT * FROM picks WHERE game_date = ? AND result = 'pending'", (game_date,)
    ).fetchall()

    if not pending:
        print("[settle] No pending picks to settle.")
        conn.close()
        return

    wins = losses = pushes = 0
    total_won = total_lost = 0.0
    settled_picks = []

    for pick in pending:
        game = game_scores.get(pick["game_id"])
        if not game:
            print(f"  Skip: game {pick['game_id']} not final yet")
            continue

        home_score = game.get("home_score", 0) or 0
        away_score = game.get("away_score", 0) or 0

        result, payout = _evaluate_pick(dict(pick), home_score, away_score, conn)

        conn.execute(
            "UPDATE picks SET result = ?, actual_payout = ?, settled_at = ? WHERE id = ?",
            (result, payout, datetime.now().isoformat(), pick["id"])
        )

        # Record CLV (closing line value) for picks where odds_history has
        # captured a closing snapshot. This is what feeds get_clv_summary()
        # → clv_multipliers in run_daily, closing the loop on per-bet-type
        # sizing. (audit I5)
        try:
            record_clv(pick["id"], pick["game_id"], pick["odds"])
        except Exception as exc:
            print(f"  CLV record skipped for pick {pick['id']}: {exc}")

        if result == "won":
            wins += 1
            total_won += payout
            print(f"  WIN:  {pick['side']:15s} ({pick['bet_type']}) → +${payout:.2f}")
        elif result == "lost":
            losses += 1
            total_lost += pick["stake"]
            print(f"  LOSS: {pick['side']:15s} ({pick['bet_type']}) → -${pick['stake']:.2f}")
        elif result == "push":
            pushes += 1
            print(f"  PUSH: {pick['side']:15s} ({pick['bet_type']})")

        # Collect for results briefing
        g_row = conn.execute("SELECT home_team_id, away_team_id FROM games WHERE game_id=?", (pick["game_id"],)).fetchone()
        if g_row:
            ha = conn.execute("SELECT abbreviation FROM teams WHERE team_id=?", (g_row["away_team_id"],)).fetchone()
            hh = conn.execute("SELECT abbreviation FROM teams WHERE team_id=?", (g_row["home_team_id"],)).fetchone()
            game_label = f"{ha['abbreviation'] if ha else '?'} @ {hh['abbreviation'] if hh else '?'}"
        else:
            game_label = "Unknown"
        profit = (payout - pick["stake"]) if result == "won" else (-pick["stake"] if result == "lost" else 0.0)
        settled_picks.append({
            "game": game_label,
            "side": pick["side"],
            "bet_type": pick["bet_type"],
            "result": result,
            "reasoning": pick["reasoning"] or "",
            "profit": round(profit, 2),
            "confidence": pick["confidence"],
            "home_score": game.get("home_score", 0) if game else 0,
            "away_score": game.get("away_score", 0) if game else 0,
        })

    # Step 3: Update bankroll
    # Correct formula: ending = starting + payout_returned_on_wins - all_stakes
    # (total_won = sum of actual_payouts on winning picks, which includes stake return)
    total_staked_today = sum(p["stake"] for p in pending)

    bankroll_row = conn.execute(
        "SELECT * FROM bankroll WHERE date = ?", (game_date,)
    ).fetchone()

    if bankroll_row:
        starting = bankroll_row["starting_balance"]
        ending = round(starting + total_won - total_staked_today, 2)
        conn.execute(
            "UPDATE bankroll SET total_won=?, total_lost=?, total_staked=?, ending_balance=?, num_wins=?, num_losses=?, num_pushes=? WHERE date=?",
            (total_won, total_lost, total_staked_today, ending, wins, losses, pushes, game_date)
        )
    else:
        prev = conn.execute(
            "SELECT ending_balance FROM bankroll WHERE date < ? ORDER BY date DESC LIMIT 1",
            (game_date,)
        ).fetchone()
        starting = prev["ending_balance"] if prev else 300.0
        ending = round(starting + total_won - total_staked_today, 2)
        conn.execute(
            "INSERT INTO bankroll (date, starting_balance, total_staked, total_won, total_lost, ending_balance, num_picks, num_wins, num_losses, num_pushes, mode) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (game_date, starting, total_staked_today, total_won, total_lost, ending, len(pending), wins, losses, pushes, MODE)
        )

    conn.commit()

    # Build 14-day model health for briefing
    health_rows = conn.execute(
        """SELECT bet_type,
                  sum(case when result='won' then 1 else 0 end) as w,
                  sum(case when result='lost' then 1 else 0 end) as l,
                  round(sum(case when result='won' then actual_payout-stake else 0 end)
                      - sum(case when result='lost' then stake else 0 end), 2) as pnl
           FROM picks
           WHERE game_date >= date(?, '-14 days') AND result IN ('won','lost','push')
           GROUP BY bet_type""",
        (game_date,)
    ).fetchall()
    model_health = {r["bet_type"]: {"w": r["w"], "l": r["l"], "pnl": r["pnl"]} for r in health_rows}

    conn.close()

    net_pnl = round(total_won - total_lost - sum(p["stake"] for p in pending if p["result"] != "push"), 2)
    net_pnl = round(total_won - total_lost, 2)
    # Correct: profit = payouts received - all stakes lost (won stakes are returned in payout)
    net_pnl = round(
        sum(p["profit"] for p in settled_picks), 2
    )

    print(f"\nSummary: {wins}W-{losses}L-{pushes}P | Won: ${total_won:.2f} | Lost: ${total_lost:.2f} | Net: ${net_pnl:+.2f}")

    # Enrich picks with Claude post-mortems
    try:
        settled_picks = _add_postmortems(settled_picks, game_date)
    except Exception as exc:
        print(f"[settle] Post-mortem generation error (non-fatal): {exc}")

    # Send results briefing to Telegram
    try:
        send_results_briefing({
            "game_date": game_date,
            "wins": wins,
            "losses": losses,
            "pushes": pushes,
            "net_pnl": net_pnl,
            "picks": settled_picks,
            "model_health": model_health,
        })
    except Exception as exc:
        print(f"[settle] Results briefing error: {exc}")

    # Send 14-day rolling performance review as a separate Telegram message
    try:
        from run_performance_review import query_picks as _qp, compute_stats as _cs, format_report as _fr, send_report as _sr
        _conn2 = sqlite3.connect(DB_PATH)
        _conn2.row_factory = sqlite3.Row
        _from = (date.today() - timedelta(days=14)).isoformat()
        _to   = (date.today() - timedelta(days=1)).isoformat()
        _rows = _qp(_from, _to, _conn2)
        _conn2.close()
        if _rows:
            _sr(_fr(_cs(_rows), _from, _to))
    except Exception as exc:
        print(f"[settle] Performance review error: {exc}")

    # Re-fit closed-loop calibration on the now-larger settled-pick set.
    # This is a no-op until 20+ ML picks have settled; after that, the new T
    # is read by the next run_daily.py invocation via apply_calibration().
    try:
        from model.calibration import compute_temperature
        compute_temperature(verbose=True)
    except Exception as exc:
        print(f"[settle] Calibration recompute error: {exc}")

def _evaluate_pick(pick, home_score, away_score, conn):
    """Evaluate a single pick. Returns (result, payout)."""
    bet_type = pick["bet_type"]
    side = pick["side"]
    odds = pick["odds"]
    stake = pick["stake"]

    # Get team abbreviations
    game = conn.execute("SELECT home_team_id, away_team_id FROM games WHERE game_id = ?", (pick["game_id"],)).fetchone()
    home_team = conn.execute("SELECT abbreviation FROM teams WHERE team_id = ?", (game["home_team_id"],)).fetchone()
    away_team = conn.execute("SELECT abbreviation FROM teams WHERE team_id = ?", (game["away_team_id"],)).fetchone()
    home_abbr = home_team["abbreviation"] if home_team else ""
    away_abbr = away_team["abbreviation"] if away_team else ""

    if bet_type == "moneyline":
        # Extract team from side (e.g., "NYY ML")
        picked_team = side.split(" ")[0]
        if picked_team == home_abbr:
            won = home_score > away_score
        else:
            won = away_score > home_score

        if home_score == away_score:
            return "push", stake  # refund
        return ("won", _calc_payout(stake, odds)) if won else ("lost", 0.0)

    elif bet_type == "run_line":
        # e.g., "NYY -1.5"
        parts = side.split(" ")
        picked_team = parts[0]
        spread = float(parts[1])

        if picked_team == home_abbr:
            adjusted = home_score + spread - away_score
        else:
            adjusted = away_score + spread - home_score

        if adjusted > 0:
            return "won", _calc_payout(stake, odds)
        elif adjusted == 0:
            return "push", stake
        return "lost", 0.0

    elif bet_type == "total":
        # e.g., "Over 8.5" or "Under 8.5"
        parts = side.split(" ")
        direction = parts[0]  # Over or Under
        line = float(parts[1])
        total_runs = home_score + away_score

        if direction == "Over":
            if total_runs > line:
                return "won", _calc_payout(stake, odds)
            elif total_runs == line:
                return "push", stake
            return "lost", 0.0
        else:  # Under
            if total_runs < line:
                return "won", _calc_payout(stake, odds)
            elif total_runs == line:
                return "push", stake
            return "lost", 0.0

    elif bet_type in ("run_line_alt", "run_line_f5"):
        # Same evaluation logic as run_line — alternate spreads (e.g. ATL -2.5)
        parts = side.split(" ")
        picked_team = parts[0]
        spread = float(parts[1])
        if picked_team == home_abbr:
            adjusted = home_score + spread - away_score
        else:
            adjusted = away_score + spread - home_score
        if adjusted > 0:
            return "won", _calc_payout(stake, odds)
        elif adjusted == 0:
            return "push", stake
        return "lost", 0.0

    elif bet_type in ("f5_total", "f5_ml"):
        # First-5-innings bets settle on innings 1-5 only, pulled from the
        # MLB linescore endpoint. If the game ended before the bottom of the
        # 5th (rain, walkoff in the 5th), the F5 bet is voided/pushed —
        # full-game scores are NOT a valid proxy.
        f5 = fetch_f5_scores(pick["game_id"])
        if not f5:
            print(f"  F5: linescore unavailable for game {pick['game_id']} — push")
            return "push", stake
        if not f5["complete"]:
            print(f"  F5: innings 1-5 incomplete for game {pick['game_id']} — push")
            return "push", stake

        home_f5 = f5["home_f5"]
        away_f5 = f5["away_f5"]

        if bet_type == "f5_ml":
            picked_team = side.split(" ")[0]
            if picked_team == home_abbr:
                won = home_f5 > away_f5
            else:
                won = away_f5 > home_f5
            if home_f5 == away_f5:
                return "push", stake
            return ("won", _calc_payout(stake, odds)) if won else ("lost", 0.0)
        else:
            # f5_total
            parts = side.split(" ")
            direction = parts[0]
            line = float(parts[1])
            f5_total_runs = home_f5 + away_f5
            if direction == "Over":
                if f5_total_runs > line:
                    return "won", _calc_payout(stake, odds)
                if f5_total_runs == line:
                    return "push", stake
                return "lost", 0.0
            else:
                if f5_total_runs < line:
                    return "won", _calc_payout(stake, odds)
                if f5_total_runs == line:
                    return "push", stake
                return "lost", 0.0

    elif bet_type == "prop":
        # Settle strikeout props via boxscore stats
        # side format: "{Player Name} {Over|Under} {line}"
        try:
            parts = side.rsplit(" ", 2)
            if len(parts) != 3:
                return "push", stake
            player_name, direction, line_str = parts
            line = float(line_str)
        except (ValueError, AttributeError):
            return "push", stake

        try:
            boxscore = fetch_pitcher_boxscore_stats(pick["game_id"])
        except Exception:
            return "push", stake

        if not boxscore:
            return "push", stake

        # Match player name — try exact lowercase first, then partial
        name_lower = player_name.lower()
        actual_ks = None
        if name_lower in boxscore:
            actual_ks = boxscore[name_lower]
        else:
            # Try last-name match
            last_name = name_lower.split()[-1]
            for k, v in boxscore.items():
                if last_name in k:
                    actual_ks = v
                    break

        if actual_ks is None:
            print(f"  PROP: {player_name} not found in boxscore — push")
            return "push", stake

        print(f"  PROP: {player_name} had {actual_ks} Ks vs line {line} {direction}")
        if direction == "Over":
            if actual_ks > line:
                return "won", _calc_payout(stake, odds)
            elif actual_ks == line:
                return "push", stake
            return "lost", 0.0
        else:  # Under
            if actual_ks < line:
                return "won", _calc_payout(stake, odds)
            elif actual_ks == line:
                return "push", stake
            return "lost", 0.0

    # Unknown bet type — mark as push (safe default)
    return "push", stake

def _calc_payout(stake, odds):
    """Calculate total payout (stake + profit)."""
    if odds < 0:
        profit = stake * (100 / abs(odds))
    else:
        profit = stake * (odds / 100)
    return round(stake + profit, 2)

def _add_postmortems(picks: list, game_date: str) -> list:
    import anthropic
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key or not picks:
        return picks

    lines = []
    for i, p in enumerate(picks, 1):
        score = f"{p['game'].split(' @ ')[0]} {p['away_score']}-{p['home_score']} {p['game'].split(' @ ')[-1]}" if "@" in p["game"] else p["game"]
        icon = "✅ WON" if p["result"] == "won" else ("❌ LOST" if p["result"] == "lost" else "➡️ PUSH")
        lines.append(
            f"{i}. {p['game']} | {p['side']} ({p['bet_type']}) | {icon} | Final: {score}\n"
            f"   Model confidence: {p['confidence']}% | Original: {p['reasoning'][:120] if p['reasoning'] else 'n/a'}"
        )

    prompt = (
        f"These MLB picks were just settled for {game_date}. "
        "For each pick, write exactly ONE tight sentence (max 20 words) explaining why it won or lost — "
        "reference the actual score and what happened. Be direct, like a sharp handicapper reviewing the night.\n\n"
        + "\n".join(lines)
        + "\n\nRespond with ONLY numbered lines matching each pick number. Nothing else."
    )

    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=400,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = resp.content[0].text.strip()

    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            idx = int(line.split(".")[0]) - 1
            text = line.split(".", 1)[1].strip()
            if 0 <= idx < len(picks):
                picks[idx]["post_mortem"] = text
        except (ValueError, IndexError):
            continue

    print(f"[settle] Post-mortems generated for {len(picks)} picks")
    return picks


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else None
    settle(d)
