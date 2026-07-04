#!/usr/bin/env python3
"""Moneyball AI — NBA Settlement
Runs at 2:00 AM ET (06:00 UTC). Settles yesterday's NBA picks.
"""
import sys, os, sqlite3
from datetime import date, timedelta, datetime

sys.path.insert(0, os.path.dirname(__file__))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

from config import DB_PATH, MODE
from nba.data.nba_client import fetch_nba_results


def _calc_payout(stake: float, odds: int) -> float:
    if odds < 0:
        return round(stake + stake * (100 / abs(odds)), 2)
    return round(stake + stake * (odds / 100), 2)


def _evaluate_nba_pick(pick: dict, home_score: int, away_score: int) -> tuple[str, float]:
    """Grade a single NBA pick. Returns (result, payout)."""
    bet_type = pick["bet_type"]
    side     = pick["side"]
    odds     = pick["odds"]
    stake    = pick["stake"]

    if bet_type == "nba_spread":
        # side format: "BOS -3.5" or "NYK +3.5"
        parts = side.split()
        team, spread_str = parts[0], parts[1]
        spread = float(spread_str)

        # Identify home/away from game field
        game = pick.get("game", "")
        teams = game.split(" @ ")
        away_abbr = teams[0].strip() if len(teams) == 2 else ""
        home_abbr = teams[1].strip() if len(teams) == 2 else ""

        if team == home_abbr:
            adjusted = home_score + spread - away_score
        else:
            adjusted = away_score - spread - home_score

        if adjusted > 0:
            return "won", _calc_payout(stake, odds)
        elif adjusted == 0:
            return "push", stake
        return "lost", 0.0

    elif bet_type == "nba_total":
        # side format: "Over 228.5" or "Under 228.5"
        parts = side.split()
        direction, line = parts[0], float(parts[1])
        total = home_score + away_score
        if direction == "Over":
            if total > line:
                return "won", _calc_payout(stake, odds)
            elif total == line:
                return "push", stake
        else:
            if total < line:
                return "won", _calc_payout(stake, odds)
            elif total == line:
                return "push", stake
        return "lost", 0.0

    elif bet_type == "nba_ml":
        parts   = pick.get("game", "").split(" @ ")
        away_a  = parts[0].strip() if len(parts) == 2 else ""
        home_a  = parts[1].strip() if len(parts) == 2 else ""
        team    = side.split()[0]
        if team == home_a:
            won = home_score > away_score
        else:
            won = away_score > home_score
        if home_score == away_score:
            return "push", stake
        return ("won", _calc_payout(stake, odds)) if won else ("lost", 0.0)

    return "push", stake


def settle(game_date: str = None):
    if not game_date:
        game_date = (date.today() - timedelta(days=1)).isoformat()

    print(f"\n{'='*60}")
    print(f"NBA SETTLEMENT — {game_date}")
    print(f"{'='*60}\n")

    results = fetch_nba_results(game_date)
    score_map = {g["game_id"]: g for g in results}

    if not score_map:
        print("[nba_settle] No final NBA scores found.")
        return

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    pending = conn.execute(
        "SELECT * FROM picks WHERE game_date=? AND result='pending' AND sport='nba'",
        (game_date,),
    ).fetchall()

    if not pending:
        print("[nba_settle] No pending NBA picks to settle.")
        conn.close()
        return

    wins = losses = pushes = 0
    total_won = total_lost = 0.0
    settled = []

    for pick in pending:
        game = score_map.get(str(pick["game_id"]))
        if not game:
            print(f"  Skip: NBA game {pick['game_id']} not final")
            continue

        home_score = game.get("home_score", 0) or 0
        away_score = game.get("away_score", 0) or 0

        result, payout = _evaluate_nba_pick(dict(pick), home_score, away_score)

        conn.execute(
            "UPDATE picks SET result=?, actual_payout=?, settled_at=? WHERE id=?",
            (result, payout, datetime.now().isoformat(), pick["id"]),
        )

        profit = (payout - pick["stake"]) if result == "won" else (-pick["stake"] if result == "lost" else 0.0)
        icon   = "✅" if result == "won" else ("❌" if result == "lost" else "➡️")

        if result == "won":
            wins += 1; total_won += payout
            print(f"  WIN:  {pick['side']:20s} → +${payout:.2f}")
        elif result == "lost":
            losses += 1; total_lost += pick["stake"]
            print(f"  LOSS: {pick['side']:20s} → -${pick['stake']:.2f}")
        else:
            pushes += 1
            print(f"  PUSH: {pick['side']:20s}")

        settled.append({
            "game": pick.get("game", ""),
            "side": pick["side"], "bet_type": pick["bet_type"],
            "result": result, "profit": round(profit, 2),
        })

    conn.commit()
    conn.close()

    net_pnl = sum(p["profit"] for p in settled)
    record  = f"{wins}W-{losses}L" + (f"-{pushes}P" if pushes else "")
    print(f"\nNBA Summary: {record} | Net: ${net_pnl:+.2f}")

    # Send results to Telegram (private only)
    try:
        import requests as _req
        token = os.environ.get("TELEGRAM_BOT_TOKEN")
        chat  = os.environ.get("TELEGRAM_CHAT_ID")
        if token and chat and settled:
            SEP = "━━━━━━━━━━━━━━━━━━━━"
            lines = [
                f"🏀 <b>NBA RESULTS — {game_date}</b>",
                f"⚾ {record} | Net: <b>${net_pnl:+.2f}</b>",
                "",
            ]
            for p in settled:
                icon = "✅" if p["result"] == "won" else ("❌" if p["result"] == "lost" else "➡️")
                lines.append(SEP)
                lines.append(f"{icon} <b>{p['result'].upper()}</b>  ·  {p['game']} — {p['side']}")
                lines.append(f"<i>${p['profit']:+.2f}</i>")
            text = "\n".join(lines)
            _req.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat, "text": text, "parse_mode": "HTML",
                      "disable_web_page_preview": True},
                timeout=15,
            )
            print("[nba_settle] Results sent to Telegram")
    except Exception as exc:
        print(f"[nba_settle] Telegram error: {exc}")


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else None
    settle(d)
