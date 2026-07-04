#!/usr/bin/env python3
"""Moneyball AI — Performance Review

Queries settled picks in a date range, computes W-L-P and ROI by bet type,
and optionally sends a Telegram summary.

Usage:
    python run_performance_review.py --from 2026-04-13
    python run_performance_review.py --from 2026-04-13 --to 2026-04-18 --send
"""
import sys
import os
import sqlite3
import argparse
import json
import requests
from datetime import date

sys.path.insert(0, os.path.dirname(__file__))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

from config import DB_PATH


def query_picks(from_date: str, to_date: str, conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        """SELECT game_date, bet_type, side, result, stake, actual_payout,
                  edge_pct, confidence, mode, odds
           FROM picks
           WHERE game_date >= ? AND game_date <= ?
             AND result IN ('won','lost','push')
           ORDER BY game_date, bet_type""",
        (from_date, to_date),
    ).fetchall()
    return [dict(r) for r in rows]


def compute_stats(rows: list[dict]) -> dict:
    overall = {"w": 0, "l": 0, "p": 0, "staked": 0.0, "pnl": 0.0}
    by_type: dict = {}
    by_date: dict = {}

    for r in rows:
        bt = r["bet_type"]
        gd = r["game_date"]
        stake = r["stake"] or 0.0
        payout = r["actual_payout"] or 0.0
        result = r["result"]

        if result == "won":
            net = payout - stake
        elif result == "lost":
            net = -stake
        else:
            net = 0.0

        # Overall
        overall["staked"] += stake
        overall["pnl"] += net
        if result == "won":
            overall["w"] += 1
        elif result == "lost":
            overall["l"] += 1
        else:
            overall["p"] += 1

        # By type
        by_type.setdefault(bt, {"w": 0, "l": 0, "p": 0, "staked": 0.0, "pnl": 0.0})
        by_type[bt]["staked"] += stake
        by_type[bt]["pnl"] += net
        if result == "won":
            by_type[bt]["w"] += 1
        elif result == "lost":
            by_type[bt]["l"] += 1
        else:
            by_type[bt]["p"] += 1

        # By date
        by_date.setdefault(gd, {"w": 0, "l": 0, "p": 0, "staked": 0.0, "mode": r.get("mode","paper")})
        by_date[gd]["staked"] += stake
        if result == "won":
            by_date[gd]["w"] += 1
        elif result == "lost":
            by_date[gd]["l"] += 1
        else:
            by_date[gd]["p"] += 1

    # Compute derived stats per type
    for bt, rec in by_type.items():
        total = rec["w"] + rec["l"]
        rec["win_pct"] = rec["w"] / total * 100 if total > 0 else None
        rec["roi_pct"] = rec["pnl"] / rec["staked"] * 100 if rec["staked"] > 0 else 0.0
        rec["flag"] = total >= 2 and (rec["win_pct"] or 0) < 40.0

    # Overall derived
    total_all = overall["w"] + overall["l"]
    overall["win_pct"] = overall["w"] / total_all * 100 if total_all > 0 else None
    overall["roi_pct"] = overall["pnl"] / overall["staked"] * 100 if overall["staked"] > 0 else 0.0

    return {"overall": overall, "by_type": by_type, "by_date": by_date}


def format_report(stats: dict, from_date: str, to_date: str) -> str:
    SEP = "━━━━━━━━━━━━━━━━━━━━"
    ov = stats["overall"]
    by_type = stats["by_type"]
    by_date = stats["by_date"]

    # Date range display
    try:
        from datetime import datetime
        fd = datetime.fromisoformat(from_date).strftime("%b %d")
        td = datetime.fromisoformat(to_date).strftime("%b %d")
        date_range = f"{fd} – {td}"
    except Exception:
        date_range = f"{from_date} to {to_date}"

    win_pct_str = f"{ov['win_pct']:.0f}%" if ov["win_pct"] is not None else "n/a"
    pnl_sign = "+" if ov["pnl"] >= 0 else ""
    roi_sign = "+" if ov["roi_pct"] >= 0 else ""

    lines = [
        f"📊 <b>PERFORMANCE REVIEW: {date_range}</b>",
        "",
        f"Overall: <b>{ov['w']}W-{ov['l']}L-{ov['p']}P ({win_pct_str})</b>",
        f"Net P&L: <b>{pnl_sign}${abs(ov['pnl']):.2f}</b>  |  "
        f"Staked: ${ov['staked']:.2f}  |  ROI: {roi_sign}{ov['roi_pct']:.1f}%",
        "",
        SEP,
        "<b>BY BET TYPE</b>",
    ]

    for bt, rec in sorted(by_type.items(), key=lambda x: -(x[1].get("win_pct") or 0)):
        wp = f"{rec['win_pct']:.0f}%" if rec["win_pct"] is not None else "n/a"
        rs = f"{rec['roi_pct']:+.1f}%"
        pnl = f"{rec['pnl']:+.2f}"
        flag = "  ⚠️ WATCH" if rec["flag"] else ""
        lines.append(
            f"  <b>{bt}</b>  {rec['w']}W-{rec['l']}L-{rec['p']}P  {wp}  ${pnl}  ROI:{rs}{flag}"
        )

    lines += ["", SEP, "<b>BY DATE</b>"]
    for gd in sorted(by_date.keys()):
        rec = by_date[gd]
        try:
            from datetime import datetime
            label = datetime.fromisoformat(gd).strftime("%b %d")
        except Exception:
            label = gd
        mode_tag = f" <i>({rec['mode']} mode)</i>" if rec.get("mode") else ""
        push_str = f"-{rec['p']}P" if rec["p"] else ""
        lines.append(f"  {label}:  {rec['w']}W-{rec['l']}L{push_str}{mode_tag}")

    lines += ["", "<i>Breakeven at -110: 52.4% | Above breakeven = profitable</i>"]
    return "\n".join(lines)


def send_report(report_text: str) -> bool:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("[review] Telegram credentials missing — cannot send")
        return False
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={
                "chat_id": chat,
                "text": report_text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=15,
        )
        ok = resp.status_code == 200 and resp.json().get("ok")
        print(f"[review] Telegram: {'sent' if ok else 'FAILED — ' + resp.text[:200]}")
        return ok
    except Exception as exc:
        print(f"[review] Telegram error: {exc}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Moneyball AI — Performance Review")
    parser.add_argument("--from", dest="from_date", required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--to", dest="to_date", default=date.today().isoformat(),
                        help="End date YYYY-MM-DD (default: today)")
    parser.add_argument("--send", action="store_true", help="Send report to Telegram private chat")
    args = parser.parse_args()

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = query_picks(args.from_date, args.to_date, conn)
    conn.close()

    if not rows:
        print(f"No settled picks found between {args.from_date} and {args.to_date}")
        return

    stats = compute_stats(rows)
    report = format_report(stats, args.from_date, args.to_date)

    # Plain-text version for terminal
    import re
    print(re.sub(r"<[^>]+>", "", report))

    if args.send:
        ok = send_report(report)
        if not ok:
            print("Telegram send failed — check credentials")


if __name__ == "__main__":
    main()
