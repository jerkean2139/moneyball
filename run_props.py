#!/usr/bin/env python3
"""Moneyball AI — Props Card

Fetches fresh prop odds, finds edges, stores them as picks, sends a Telegram
message.

Recommended cron (server-side):
    0  12 * * *  run_props.py --window early   # 12:00 PM ET — afternoon slate
    30 16 * * *  run_props.py --window late    # 4:30 PM ET  — evening slate

This gives evening-game props ~3 hours of fresher line/lineup data than the
single-noon-post that the system was running before.
"""
import sys
import os
import json
import argparse
import sqlite3
from datetime import date, datetime, timezone, timedelta
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(__file__))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

import requests

from config import DB_PATH, MODE
from data.props_client import fetch_prop_odds, find_prop_edges, find_batter_edges
from strategy.kelly import calculate_potential_payout
from strategy.bankroll import get_current_bankroll
from notifications import _fmt_time

ET = ZoneInfo("America/New_York")
EVENING_CUTOFF_HOUR_ET = 17  # 5 PM ET — games at/after this go in the late window


def _send_telegram(text: str, chat_id: str = None) -> bool:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat  = chat_id or os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return False
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={
                "chat_id":                chat,
                "text":                   text,
                "parse_mode":             "HTML",
                "disable_web_page_preview": True,
            },
            timeout=15,
        )
        return resp.status_code == 200 and resp.json().get("ok")
    except Exception as exc:
        print(f"[run_props] Telegram error: {exc}")
        return False


def _get_player_name(conn: sqlite3.Connection, player_id: int) -> str:
    """Return player full name, checking the players table then MLB Stats API."""
    row = conn.execute(
        "SELECT name FROM players WHERE player_id = ?", (player_id,)
    ).fetchone()
    if row and row["name"]:
        return row["name"]
    try:
        r = requests.get(
            f"https://statsapi.mlb.com/api/v1/people/{player_id}",
            timeout=10,
        )
        name = r.json()["people"][0]["fullName"]
        conn.execute(
            "INSERT OR REPLACE INTO players (player_id, name) VALUES (?, ?)",
            (player_id, name),
        )
        conn.commit()
        return name
    except Exception:
        return ""


def _load_pitcher_stats(conn: sqlite3.Connection, game_id: int) -> tuple[dict, dict]:
    """Return (home_pitcher_stats, away_pitcher_stats), each with 'player_name' key."""
    g = conn.execute(
        "SELECT home_starter_id, away_starter_id FROM games WHERE game_id = ?",
        (game_id,),
    ).fetchone()
    if not g:
        return {}, {}

    def _load(pid):
        if not pid:
            return {}
        row = conn.execute(
            "SELECT * FROM pitcher_stats WHERE player_id = ? ORDER BY stat_date DESC LIMIT 1",
            (pid,),
        ).fetchone()
        if not row:
            return {}
        stats = dict(row)
        stats["player_name"] = _get_player_name(conn, pid)
        return stats

    return _load(g["home_starter_id"]), _load(g["away_starter_id"])


def _format_props_card(prop_picks: list[dict], game_date: str) -> str:
    SEP = "━━━━━━━━━━━━━━━━━━━━"

    t1 = [p for p in prop_picks if p.get("tier", 1) == 1]
    t2 = [p for p in prop_picks if p.get("tier", 1) == 2]
    t3 = [p for p in prop_picks if p.get("tier", 1) == 3]

    lines = [
        f"⚾ <b>MONEYBALL AI — PROPS CARD</b>",
        f"📅 {game_date}  ·  Lineups confirmed",
        "",
    ]

    if not prop_picks:
        lines.append("😴 No props cleared thresholds today.")
        return "\n".join(lines)

    def _render_picks(picks, section_header):
        if not picks:
            return
        lines.append(f"<b>{section_header}</b>")
        lines.append("")
        for i, p in enumerate(picks, 1):
            conf  = p.get("confidence", 0)
            edge  = p.get("edge_pct", 0)
            label = p.get("label", "K")
            conf_e = "💎" if conf >= 80 else ("🔥🔥" if conf >= 70 else "🔥")
            game_time = _fmt_time(p.get("game_time", ""))
            time_str  = f"  🕐 {game_time}" if game_time else ""

            lines.append(SEP)
            lines.append(f"{conf_e} <b>{p.get('game','')}</b>{time_str}")
            lines.append(
                f"📌 <b>{p['player_name']} {label} {p['prop_side']} {p['line']}</b>  ({p['odds']:+d})"
            )
            lines.append(f"🎯 {conf}% conf  |  ⚡ {edge:.1%} edge")
            lines.append(
                f"💰 1u  ·  ${p['stake']:.2f}  →  <b>${p['payout']:.2f}</b>"
            )
            lines.append(f"<i>{p.get('reasoning','')[:110]}</i>")
            lines.append("")

    if t1:
        _render_picks(t1, "🏆 TIER 1 — STRIKEOUTS  (Best Model, 8%+ Edge)")
    if t2:
        _render_picks(t2, "📊 TIER 2 — HITS / TOTAL BASES  (Team Model, 12%+ Edge)")
    if t3:
        _render_picks(t3, "💣 TIER 3 — HOME RUNS  (High Variance, 15%+ Edge)")

    total_staked = sum(p["stake"] for p in prop_picks)
    lines.append(SEP)
    lines.append(
        f"📊 <b>{len(t1)} K  ·  {len(t2)} H/TB  ·  {len(t3)} HR  ·  ${total_staked:.2f} total</b>"
    )
    lines.append("<i>Tier 1 = highest confidence · Tier 2-3 = use smaller sizing</i>")
    return "\n".join(lines)


def _in_window(game_time_iso: str, window: str) -> bool:
    """True if a game's start time falls in the requested window.

    window: 'early' = first pitch before 5 PM ET
            'late'  = first pitch at or after 5 PM ET
            'all'   = any time (default)

    Games with no parseable time are conservatively included in the 'early'
    window so we don't lose them entirely.
    """
    if window == "all":
        return True
    if not game_time_iso:
        return window == "early"
    try:
        dt = datetime.fromisoformat(game_time_iso.replace("Z", "+00:00")).astimezone(ET)
        is_evening = dt.hour >= EVENING_CUTOFF_HOUR_ET
        return is_evening if window == "late" else not is_evening
    except Exception:
        return window == "early"


def run(game_date: str = None, window: str = "all"):
    if not game_date:
        game_date = date.today().isoformat()

    print(f"\n{'='*60}")
    print(f"MONEYBALL AI — Props Card for {game_date}  [window={window}]")
    print(f"{'='*60}\n")

    # Fetch fresh prop odds from Odds API
    fetch_prop_odds()

    bankroll = get_current_bankroll()
    uv = 5.0  # fixed $5/unit for props

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    # Get today's games, filtered by window
    all_games = conn.execute(
        """SELECT game_id, game_date, home_team_id, away_team_id, game_time
           FROM games
           WHERE game_date = ?
             AND status NOT IN ('Final', 'Game Over', 'final', 'game over')""",
        (game_date,),
    ).fetchall()
    games = [g for g in all_games if _in_window(g["game_time"], window)]
    print(f"[run_props] {len(games)} of {len(all_games)} game(s) match window '{window}'")

    all_prop_picks = []

    for game in games:
        gid = game["game_id"]
        home_p_stats, away_p_stats = _load_pitcher_stats(conn, gid)

        # Load team batting stats for batter props
        def _load_batting(team_id):
            row = conn.execute(
                "SELECT * FROM team_batting WHERE team_id = ? ORDER BY stat_date DESC LIMIT 1",
                (team_id,),
            ).fetchone()
            return dict(row) if row else {"runs_per_game": 4.3, "ops": 0.720}

        home_bat = _load_batting(game["home_team_id"])
        away_bat = _load_batting(game["away_team_id"])

        # Team abbreviations for display
        home_team = conn.execute(
            "SELECT abbreviation FROM teams WHERE team_id = ?", (game["home_team_id"],)
        ).fetchone()
        away_team = conn.execute(
            "SELECT abbreviation FROM teams WHERE team_id = ?", (game["away_team_id"],)
        ).fetchone()
        home_abbr = home_team["abbreviation"] if home_team else "HOME"
        away_abbr = away_team["abbreviation"] if away_team else "AWAY"
        game_label = f"{away_abbr} @ {home_abbr}"
        game_time  = game["game_time"] or ""

        def _make_pick(e, player_name_key="player_name", tier=1, label="K"):
            stake    = round(uv, 2)
            payout   = calculate_potential_payout(stake, e["odds"])
            side_str = f"{e[player_name_key]} {e['side']} {e['line']}"
            return {
                "game_id":         gid,
                "game":            game_label,
                "game_time":       game_time,
                "bet_type":        "prop",
                "side":            side_str,
                "odds":            e["odds"],
                "units":           1.0,
                "stake":           stake,
                "payout":          payout,
                "potential_payout": payout,
                "confidence":      e["confidence"],
                "edge_pct":        e["edge_pct"],
                "reasoning":       e.get("reasoning", ""),
                "player_name":     e[player_name_key],
                "line":            e["line"],
                "prop_side":       e["side"],
                "label":           label,
                "tier":            tier,
                "mode":            MODE,
            }

        # Tier 1: Strikeout props (pitcher-specific, best model)
        for p_stats in (home_p_stats, away_p_stats):
            if not p_stats:
                continue
            pitcher_name = p_stats.get("player_name", "")
            if not pitcher_name:
                continue
            for e in find_prop_edges(gid, p_stats, pitcher_name=pitcher_name)[:1]:
                all_prop_picks.append(_make_pick(e, tier=1, label="K"))

        # Tier 2 & 3: Batter props (team-level model)
        # Home batters vs away pitcher
        if home_p_stats and away_p_stats:
            for e in find_batter_edges(gid, home_bat, away_p_stats)[:2]:
                tier  = e.get("tier", 2)
                label = e.get("label", "Hits")
                all_prop_picks.append(_make_pick(e, tier=tier, label=label))
            # Away batters vs home pitcher
            for e in find_batter_edges(gid, away_bat, home_p_stats)[:2]:
                tier  = e.get("tier", 2)
                label = e.get("label", "Hits")
                all_prop_picks.append(_make_pick(e, tier=tier, label=label))

    # Deduplicate by player+side (highest edge wins per unique bet)
    seen: dict = {}
    deduped = []
    for p in sorted(all_prop_picks, key=lambda x: -x["edge_pct"]):
        key = p["side"]
        if key not in seen:
            seen[key] = True
            deduped.append(p)

    # Cap each tier separately: 5 strikeouts, 4 batter hits/TB, 2 HR
    t1 = [p for p in deduped if p["tier"] == 1][:5]
    t2 = [p for p in deduped if p["tier"] == 2][:4]
    t3 = [p for p in deduped if p["tier"] == 3][:2]
    deduped = t1 + t2 + t3

    # Store in picks table (skip if already stored today for this player+side)
    for pick in deduped:
        existing = conn.execute(
            "SELECT id FROM picks WHERE game_date = ? AND side = ? AND bet_type = 'prop'",
            (game_date, pick["side"]),
        ).fetchone()
        if not existing:
            conn.execute(
                """INSERT INTO picks
                   (game_id, game_date, bet_type, side, odds, units, unit_value, stake,
                    potential_payout, risk_rating, edge_pct, confidence, reasoning, mode)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    pick["game_id"], game_date, "prop", pick["side"], pick["odds"],
                    1.0, uv, pick["stake"], pick["potential_payout"],
                    2,  # moderate risk
                    pick["edge_pct"], pick["confidence"], pick["reasoning"], MODE,
                ),
            )
    conn.commit()
    conn.close()

    # Format and send Telegram message
    text = _format_props_card(deduped, game_date)
    print(text.replace("<b>", "").replace("</b>", "").replace("<i>", "").replace("</i>", ""))

    ok = _send_telegram(text)
    print(f"[run_props] Private: {'sent' if ok else 'FAILED'}")

    channel_id = os.environ.get("TELEGRAM_CHANNEL_ID")
    if channel_id:
        ok_ch = _send_telegram(text, chat_id=channel_id)
        print(f"[run_props] Channel: {'sent' if ok_ch else 'FAILED'}")
    print(f"[run_props] {len(deduped)} prop pick(s) for {game_date}")
    return deduped


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Moneyball AI — Props Card")
    parser.add_argument("date", nargs="?", default=None,
                        help="Game date YYYY-MM-DD (default: today)")
    parser.add_argument("--window", choices=("early", "late", "all"), default="all",
                        help="early = pre-5 PM ET games, late = 5 PM ET and later, all = both")
    args = parser.parse_args()
    run(args.date, window=args.window)
