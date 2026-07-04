#!/usr/bin/env python3
"""Moneyball AI — Notification Clients (Telegram + SMS)

Sends the daily betting card via Telegram Bot API with inline keyboard
buttons for per-pick reasoning.  Also includes a callback polling handler
so the bot can respond when a user taps "Why?" on a pick.

Uses only `requests` and stdlib — no external telegram/twilio libraries.
"""
import sys, os, json, time, argparse
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
sys.path.insert(0, os.path.dirname(__file__))

import requests
try:
    from card_image import generate_card_image
    _CARD_IMAGE_OK = True
except Exception:
    _CARD_IMAGE_OK = False

ET = ZoneInfo("America/New_York")  # DST-aware; auto-handles EDT/EST transitions

def _fmt_time(iso: str) -> str:
    """Convert ISO UTC string to readable ET time, e.g. '6:40 PM ET'."""
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(ET)
        return dt.strftime("%-I:%M %p ET")
    except Exception:
        return ""

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CARD_CACHE_PATH = "/tmp/moneyball_last_card.json"

_SLASH_PROMPTS = {
    "/parlay": (
        "Build me a parlay from today's card only — no picks outside the model output.\n\n"
        "Target: 3-4 legs, $100 stake, aiming for +250 to +450 payout range.\n\n"
        "Legs in priority order:\n"
        "1. Moneylines and F5 MLs from today's highest-confidence picks first\n"
        "2. Totals (over/under) if the model has strong edge — 65%+ confidence only\n"
        "3. One player prop only if it's a hit/RBI/run scored prop at 70%+ confidence — no strikeout props\n\n"
        "For each leg: the pick, the odds, and one sentence on why the model likes it.\n"
        "Then show me the combined parlay odds and estimated $100 payout.\n\n"
        "If you can't hit the payout target without weak legs, say so and build the best 3-leg version instead."
    ),
    "/props": (
        "From today's card and model data, give me the best player prop plays.\n\n"
        "Focus on: hit props, RBI props, runs scored props — 65%+ model confidence only.\n"
        "Skip strikeout props entirely.\n\n"
        "For each prop: player, line, odds, confidence %, and one sentence on why the model backs it.\n"
        "Top 3 max. If fewer than 3 are strong, only list the strong ones — don't pad with weak plays."
    ),
    "/straight": (
        "Summarize today's best straight bets from the card, ranked by confidence.\n\n"
        "For each pick: game, side, bet type, odds, confidence %, edge, units, and one sentence on why.\n"
        "Lead with the top 3 plays, then list the rest below."
    ),
    "/card": (
        "Give me a quick rundown of today's full card — all picks, bet types, odds, and confidence. Keep it tight."
    ),
    "/parlay safe": (
        "Build me a conservative parlay from today's card only — 2-3 legs maximum.\n\n"
        "Target: $100 stake, payout range +130 to +220. Prioritize certainty over upside.\n\n"
        "Only use picks at 70%+ confidence. MLs and F5 MLs only — no totals, no props, no run lines.\n\n"
        "For each leg: pick, odds, one sentence why. Then combined odds and $100 payout.\n"
        "If fewer than 2 picks hit 70%+, tell me and recommend the single best straight bet instead."
    ),
    "/parlay aggressive": (
        "Build me an aggressive parlay from today's card only — 4-5 legs.\n\n"
        "Target: $100 stake, aiming for +500 or better. Prioritize payout over safety.\n\n"
        "Use the highest-edge picks across all bet types: MLs, totals, run lines, and one prop if 65%+ confidence.\n"
        "Skip anything under 60% confidence.\n\n"
        "For each leg: pick, odds, one sentence why. Then combined odds and $100 payout.\n"
        "Flag which legs are the weakest links."
    ),
    "/alltime": (
        "Show me my all-time record vs the 14-day rolling record side by side.\n"
        "Break down by bet type. Flag any bet types where the 14-day window is "
        "noticeably worse than all-time (regression candidates) or noticeably "
        "better (hot-streak candidates). Use the data already in your context — "
        "do NOT ask for more data."
    ),
}


def _parse_placed_command(text: str) -> tuple[str, int] | None:
    """Parse '/placed <bet description> at <odds>' → (description, odds_int).

    Examples it accepts:
        /placed BOS ML at -135
        /placed Yankees over 8.5 at +110
        /placed F5 BOS at -120

    Returns None on parse failure.
    """
    import re
    body = text.split(maxsplit=1)
    if len(body) < 2:
        return None
    rest = body[1].strip()
    # Match the LAST occurrence of " at <odds>" so descriptions can include
    # the word "at" (e.g. "Yanks at Tigers ML at -150").
    m = re.search(r"\s+at\s+([+-]?\d+)\s*$", rest, re.IGNORECASE)
    if not m:
        return None
    odds = int(m.group(1))
    description = rest[:m.start()].strip()
    if not description:
        return None
    return description, odds


def _format_placed_prompt(description: str, placed_odds: int) -> str:
    """Build the analysis request for /placed. The chat module's MATH PRIMER
    teaches the LLM the formulas; here we just hand it clean inputs."""
    return (
        f"The user just placed this bet: '{description}' at {placed_odds:+d}.\n\n"
        f"Find the matching pick in today's card. Then walk through:\n"
        f"1. Model fired at what odds vs placed at {placed_odds:+d} — show both lines\n"
        f"2. Implied probability at each line (show the math)\n"
        f"3. Edge at model line vs edge at placed line — points lost to the worse line\n"
        f"4. EV per $1 at each line — how much EV was given up\n"
        f"5. If edge < 5% at the placed line, flag that the bet is no longer +EV\n"
        f"6. Recompute fractional Kelly stake at the placed odds for the user's "
        f"current bankroll — that's their TRUE unit size now\n\n"
        f"Keep it short — 5-8 lines. Show the arithmetic so the user can verify it."
    )


def _format_math_prompt(description: str) -> str:
    """Request a math-focused breakdown of a specific pick (no placed odds)."""
    return (
        f"Walk through the math behind this pick: '{description}'.\n\n"
        f"Show:\n"
        f"1. Model probability vs implied probability (what the line says)\n"
        f"2. Edge in percentage points\n"
        f"3. Fair price (no-vig) vs the offered price\n"
        f"4. EV per $1 staked\n"
        f"5. The Kelly math behind the unit choice (full Kelly, then 20% fraction)\n\n"
        f"Pull the numbers from today's card. Keep it tight — under 8 lines."
    )

_HELP_TEXT = (
    "⚾ <b>Moneyball AI — Commands</b>\n\n"
    "<b>Today's Card</b>\n"
    "/card — Full picks card\n"
    "/straight — Straight bets ranked by confidence\n"
    "/props — Best player props (hits/RBIs/runs)\n\n"
    "<b>Parlays</b>\n"
    "/parlay — Standard (3-4 legs, +250–+450)\n"
    "/parlay safe — Conservative (2-3 legs, +130–+220)\n"
    "/parlay aggressive — High upside (4-5 legs, +500+)\n\n"
    "<b>Pick Math</b>\n"
    "/math &lt;bet&gt; — Full breakdown: implied prob, edge, fair price, EV, Kelly\n"
    "/placed &lt;bet&gt; at &lt;odds&gt; — Model odds vs your placed odds; "
    "edge gap, EV lost, recomputed Kelly stake\n\n"
    "<b>Horses</b>\n"
    "/derby — Handicap the Kentucky Derby (if a card has been ingested)\n"
    "/horses &lt;slug&gt; — Handicap any saved race card\n\n"
    "<b>Stats</b>\n"
    "/record — W-L-P and unit record since Apr 13\n"
    "/alltime — All-time vs 14-day rolling, by bet type\n"
    "/bankroll — Current balance, unit size, today's exposure\n\n"
    "<b>Info</b>\n"
    "/guide — How to get the most out of this bot\n\n"
    "Or just <b>type anything</b> — ask about a game, build a custom parlay, "
    "or tell me your placed line for any bet on the card."
)

_GUIDE_TEXT = (
    "📖 <b>Moneyball AI — User Guide</b>\n\n"
    "<b>Slash Commands (fastest way in)</b>\n"
    "/card — See today's model output\n"
    "/straight — Ranked straight bet summary\n"
    "/parlay — Auto-built 3-4 leg parlay ~$100\n"
    "/props — Top player props (no strikeout props)\n\n"
    "<b>How to get better answers</b>\n"
    "• Be specific about stake: <i>\"build a parlay I can put $50 on\"</i>\n"
    "• Set a target payout: <i>\"I want at least +300\"</i>\n"
    "• Anchor to today: <i>\"from today's card only\"</i>\n"
    "• Specify bet types: <i>\"ML and totals only, no run lines\"</i>\n"
    "• Ask for reasoning: <i>\"why does the model like MIN today?\"</i>\n\n"
    "<b>What the bot knows</b>\n"
    "✅ Today's full model card (all picks + reviewed games)\n"
    "✅ 14-day model health by bet type\n"
    "✅ Current bankroll and paper mode tracking\n"
    "✅ Your conversation history (remembers this thread)\n\n"
    "<b>What it doesn't know</b>\n"
    "❌ Live odds from your sportsbook\n"
    "❌ Breaking news after the model ran (injuries, lineup changes)\n"
    "❌ Your account limits or promos\n\n"
    "<b>Example prompts that work well</b>\n"
    "<i>\"Build me a 3-leg parlay under +400 using only the F5 MLs\"</i>\n"
    "<i>\"Which of today's totals do you feel strongest about and why?\"</i>\n"
    "<i>\"Skip the run lines — give me straight ML picks ranked 1-5\"</i>\n"
    "<i>\"Is there a player prop worth adding to my parlay if I already have DET and AZ ML?\"</i>"
)


def _fetch_record_text() -> str:
    try:
        import sqlite3 as _sq
        from config import DB_PATH
        conn = _sq.connect(DB_PATH)
        conn.row_factory = _sq.Row

        overall = conn.execute("""
            SELECT
              sum(case when result='won'  then 1 else 0 end) as w,
              sum(case when result='lost' then 1 else 0 end) as l,
              sum(case when result='push' then 1 else 0 end) as p,
              sum(case when result='won'  then units else 0 end)
            - sum(case when result='lost' then units else 0 end) as net_units,
              sum(case when result='won'  then actual_payout - stake else 0 end)
            - sum(case when result='lost' then stake else 0 end) as net_pnl
            FROM picks WHERE result IN ('won','lost','push') AND game_date >= '2026-04-13'
        """).fetchone()

        by_day = conn.execute("""
            SELECT game_date,
              sum(case when result='won'  then 1 else 0 end) as w,
              sum(case when result='lost' then 1 else 0 end) as l,
              sum(case when result='push' then 1 else 0 end) as p,
              sum(case when result='won'  then units else 0 end)
            - sum(case when result='lost' then units else 0 end) as net_units,
              sum(case when result='won'  then actual_payout - stake else 0 end)
            - sum(case when result='lost' then stake else 0 end) as pnl
            FROM picks WHERE result IN ('won','lost','push') AND game_date >= '2026-04-13'
            GROUP BY game_date ORDER BY game_date
        """).fetchall()

        conn.close()

        w, l, p = overall["w"] or 0, overall["l"] or 0, overall["p"] or 0
        total = w + l
        wp = f"{w/total*100:.0f}%" if total > 0 else "—"
        nu = overall["net_units"] or 0
        pnl = overall["net_pnl"] or 0.0
        pnl_sign = "+" if pnl >= 0 else "-"
        nu_sign  = "+" if nu  >= 0 else "-"

        SEP = "━━━━━━━━━━━━━━━━━━━━"
        lines = [
            "📊 <b>MONEYBALL AI — RECORD SINCE APR 13</b>",
            "",
            f"🏆 <b>Overall: {w}W-{l}L" + (f"-{p}P" if p else "") + f"  ({wp})</b>",
            f"📈 Units: <b>{nu_sign}{abs(nu):.1f}u</b>  ·  P&amp;L: <b>{pnl_sign}${abs(pnl):.2f}</b>",
            "",
            SEP,
            "<b>Day-by-Day</b>",
            "<code>Date       W  L  P   Units    P&L</code>",
            "<code>─────────────────────────────────</code>",
        ]

        running_u = 0.0
        for d in by_day:
            date_str = d["game_date"][5:]  # MM-DD
            dw, dl, dp = d["w"] or 0, d["l"] or 0, d["p"] or 0
            du = d["net_units"] or 0.0
            dpnl = d["pnl"] or 0.0
            running_u += du
            us = "+" if du >= 0 else "-"
            push_str = f"-{dp}" if dp else "  "
            ps = "+" if dpnl >= 0 else "-"
            lines.append(
                f"<code>{date_str}    {dw:2d} {dl:2d} {push_str}  {us}{abs(du):4.1f}u  {ps}${abs(dpnl):.2f}</code>"
            )

        lines += [
            "<code>─────────────────────────────────</code>",
            f"<code>TOTAL      {w:2d} {l:2d}    {nu_sign}{abs(nu):4.1f}u  {pnl_sign}${abs(pnl):.2f}</code>",
        ]
        return "\n".join(lines)
    except Exception as exc:
        return f"⚠️ Could not fetch record: {exc}"


def _fetch_bankroll_text() -> str:
    try:
        import sqlite3 as _sq
        from config import DB_PATH
        conn = _sq.connect(DB_PATH)
        conn.row_factory = _sq.Row
        latest = conn.execute(
            "SELECT date, ending_balance, mode, roi_pct FROM bankroll ORDER BY date DESC LIMIT 1"
        ).fetchone()
        start = conn.execute(
            "SELECT starting_balance FROM bankroll ORDER BY date ASC LIMIT 1"
        ).fetchone()
        today_picks = conn.execute(
            "SELECT sum(stake) as at_risk FROM picks WHERE game_date = date('now') AND result IS NULL"
        ).fetchone()
        conn.close()
        if not latest:
            return "⚠️ No bankroll data found."
        bal = latest["ending_balance"]
        orig = start["starting_balance"] if start else 300.0
        change = bal - orig
        sign = "+" if change >= 0 else "-"
        at_risk = today_picks["at_risk"] or 0.0
        unit = bal * 0.05
        SEP = "━━━━━━━━━━━━━━━━━━━━"
        lines = [
            "💰 <b>MONEYBALL AI — BANKROLL</b>",
            f"<i>As of {latest['date']}  ·  {latest['mode']} mode</i>",
            "",
            SEP,
            f"💵 <b>Balance: ${bal:.2f}</b>  (started ${orig:.0f}  ·  {sign}${abs(change):.2f})",
            f"🎯 Unit size: <b>${unit:.2f}</b>  (5% of bankroll)",
            f"⚠️ At risk today: <b>${at_risk:.2f}</b>",
        ]
        return "\n".join(lines)
    except Exception as exc:
        return f"⚠️ Could not fetch bankroll: {exc}"


def _private_chat_ids() -> list[str]:
    ids = [os.environ.get("TELEGRAM_CHAT_ID", "")]
    extra = os.environ.get("TELEGRAM_CHAT_ID_2", "").strip()
    if extra:
        ids.append(extra)
    return [i for i in ids if i]


# ---------------------------------------------------------------------------
# Telegram — message formatting
# ---------------------------------------------------------------------------

def _conf_emoji(confidence: int) -> str:
    if confidence >= 85:
        return "💎"
    if confidence >= 75:
        return "🔥🔥"
    if confidence >= 65:
        return "🔥"
    return "⚡"


def _risk_emoji(risk_lbl: str) -> str:
    rl = risk_lbl.lower()
    if "high" in rl:
        return "🔴"
    if "moderate" in rl or "medium" in rl:
        return "🟡"
    return "🟢"


def _sort_key_game_time(pick: dict):
    """Sort key: parse raw UTC time string to epoch seconds, fallback to high value."""
    raw = pick.get("time", "") or ""
    try:
        from datetime import timezone
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt.timestamp()
    except Exception:
        return 9999999999.0


def _format_telegram_message(card: dict, show_bankroll: bool = False) -> str:
    """Format the straight-picks card sorted by game time (earliest ET first).
    Parlays are NOT included here — they go in a separate post.
    """
    card_date = card.get("date", "Unknown")
    all_picks = card.get("picks", [])
    # Props post separately at noon — never mix into the morning card
    picks     = [p for p in all_picks if p.get("bet_type", "").lower() != "prop"]
    summary   = card.get("summary", {})

    SEP = "━━━━━━━━━━━━━━━━━━━━"

    lines = []
    lines.append(f"🎯 <b>MONEYBALL AI — {card_date}</b>")
    lines.append(f"⚾ MLB Daily Picks")
    lines.append("")

    if not picks:
        lines.append("😴 <b>No plays today.</b> Model found no edges above threshold.")
        lines.append("")
        games_reviewed = card.get("games_reviewed", [])
        if games_reviewed:
            top = sorted(games_reviewed, key=lambda g: g.get("confidence", 0), reverse=True)[:5]
            lines.append("<b>Top games by model confidence:</b>")
            for g in top:
                conf = g.get("confidence", 0)
                game = g.get("game", "")
                hw   = round(g.get("home_win_prob", 0.5) * 100)
                aw   = round(g.get("away_win_prob", 0.5) * 100)
                lines.append(f"  {game}  —  {conf}% conf  |  {g.get('away_abbr','')} {aw}% vs {g.get('home_abbr','')} {hw}%")
        return "\n".join(lines)

    # Sort by game time (earliest ET first), then confidence within same game
    sorted_picks = sorted(picks, key=lambda p: (_sort_key_game_time(p), -p.get("confidence", 0)))

    for rank, p in enumerate(sorted_picks, 1):
        game      = p.get("game", "")
        side      = p.get("side", "")
        odds      = p.get("odds", "")
        bet_type  = p.get("bet_type", "")
        units     = p.get("units", 0)
        stake     = p.get("stake", "$0.00")
        payout    = p.get("potential_payout", "$0.00")
        confidence= p.get("confidence", 0)
        edge      = p.get("edge", "0.0%")
        risk_lbl  = p.get("risk_label", "Standard")
        tag       = p.get("tag", "")
        game_time = _fmt_time(p.get("time", ""))

        conf_e = _conf_emoji(confidence)
        risk_e = _risk_emoji(risk_lbl)

        lines.append(SEP)
        lines.append(f"🏆 <b>#{rank}  ·  {game}</b>" + (f"  🕐 {game_time}" if game_time else ""))
        lines.append(f"📌 <b>{side}</b>  ({odds})  ·  {bet_type}")
        lines.append(f"{conf_e} {confidence}% conf  |  ⚡ {edge} edge  |  {risk_e} {risk_lbl}")
        lines.append(f"💰 {units}u  ·  {stake}  →  <b>{payout}</b>")
        if tag:
            lines.append(f"🏷 {tag}")
        lines.append("")

    straight_count = len(sorted_picks)
    straight_units = sum(p.get("units", 0) for p in sorted_picks)
    straight_stake = sum(
        float(str(p.get("stake", "$0")).replace("$", "")) for p in sorted_picks
    )
    lines.append(SEP)
    lines.append(
        f"📊 <b>{straight_count} picks  ·  {round(straight_units,1)}u  ·  ${straight_stake:.2f} staked</b>"
    )

    if show_bankroll:
        bankroll_info = card.get("bankroll", {})
        bal  = bankroll_info.get("current")
        mode = card.get("mode", "paper")
        if bal is not None:
            lines.append(f"💰 <b>Bankroll: ${bal:.2f}</b>  ·  {mode} mode")

    games_reviewed = card.get("games_reviewed", [])
    if games_reviewed:
        lines.append(f"📋 <i>{len(games_reviewed)} other games reviewed — tap below for any game's breakdown</i>")

    return "\n".join(lines)


def _format_parlay_message(card: dict, show_bankroll: bool = False) -> str | None:
    """Format parlays as a separate post. Returns None if no parlays."""
    parlays   = card.get("parlays", [])
    card_date = card.get("date", "Unknown")
    if not parlays:
        return None

    SEP = "━━━━━━━━━━━━━━━━━━━━"
    lines = [
        f"🎲 <b>MONEYBALL AI — PARLAYS  ·  {card_date}</b>",
        f"⚾ Best combined plays from today's card",
        "",
    ]

    for p in parlays:
        tag    = p.get("tag", "Parlay")
        odds   = p.get("odds", "")
        stake  = p.get("stake", "$0.00")
        payout = p.get("potential_payout", "$0.00")
        conf   = p.get("confidence", 0)
        edge   = p.get("edge", "0.0%")
        legs   = p.get("legs", [])

        lines.append(SEP)
        lines.append(f"🔗 <b>{tag}</b>  ({odds})")
        lines.append(f"🎯 {conf}% combined prob  |  ⚡ {edge} edge")
        lines.append(f"💰 1u  ·  {stake}  →  <b>Potential: {payout}</b>")
        lines.append("<b>Legs:</b>")
        for leg in legs:
            lines.append(f"  ✅ {leg}")
        lines.append("")

    total_stake = sum(
        float(str(p.get("stake", "$0")).replace("$", "")) for p in parlays
    )
    lines.append(SEP)
    lines.append(f"📊 <b>{len(parlays)} parlay(s)  ·  ${total_stake:.2f} total</b>")
    lines.append("<i>Parlays are 1u each — all legs must win</i>")
    return "\n".join(lines)


def _build_inline_keyboard(picks: list, games_reviewed: list = None) -> dict:
    """Build an InlineKeyboardMarkup.

    Picks get a 'Why [side]?' button.
    All other reviewed games get a tap-for-breakdown button.

    callback_data formats:
      reason_<idx>  — pick by index in picks list
      game_<idx>    — reviewed game by index in games_reviewed list
    """
    keyboard = []

    for idx, p in enumerate(picks):
        rank = p.get("rank", idx + 1)
        game = p.get("game", "")
        side = p.get("side", "")
        keyboard.append([{
            "text": f"🔍 Pick #{rank} · {game} — Why {side}?",
            "callback_data": f"reason_{idx}",
        }])

    if games_reviewed:
        # Two buttons per row for reviewed games
        row = []
        for idx, g in enumerate(games_reviewed):
            conf = g.get("confidence", 0)
            label = f"⚾ {g.get('game', '')}  {conf}%"
            row.append({"text": label, "callback_data": f"game_{idx}"})
            if len(row) == 2:
                keyboard.append(row)
                row = []
        if row:
            keyboard.append(row)

    return {"inline_keyboard": keyboard}


# ---------------------------------------------------------------------------
# Card caching (for callback handler)
# ---------------------------------------------------------------------------

def _save_card_cache(card: dict) -> None:
    """Persist the card to a JSON file so the polling process can look up
    reasoning by pick index."""
    try:
        with open(CARD_CACHE_PATH, "w") as fh:
            json.dump(card, fh)
    except Exception as exc:
        print(f"[notifications] Failed to cache card: {exc}")


def _load_card_cache() -> dict | None:
    """Load the most recently cached card, or None."""
    try:
        with open(CARD_CACHE_PATH, "r") as fh:
            return json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------------------
# Telegram — send card
# ---------------------------------------------------------------------------

def send_telegram(card: dict, chat_id: str = None, bot_token: str = None) -> bool:
    """Send the daily card to Telegram with inline keyboard buttons.

    Parameters override environment variables TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID.
    Returns True on success, False on failure.
    """
    token = bot_token or os.environ.get("TELEGRAM_BOT_TOKEN")
    chats = [chat_id] if chat_id else _private_chat_ids()

    if not token or not chats:
        print("[notifications] Telegram credentials missing (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID)")
        return False

    print("[notifications] Sending Telegram...")

    try:
        text = _format_telegram_message(card, show_bankroll=True)
        try:
            from data.odds_client import get_odds_api_usage
            u = get_odds_api_usage()
            if u.get("updated_at"):
                pct = u["used"] * 100 // max(u["quota"], 1)
                text += (
                    f"\n\n🔑 <i>Odds API: {u['used']:,}/{u['quota']:,} requests used "
                    f"({pct}%)  ·  resets 1st of month</i>"
                )
        except Exception:
            pass
        picks = card.get("picks", [])
        games_reviewed = card.get("games_reviewed", [])
        reply_markup = _build_inline_keyboard(picks, games_reviewed) if (picks or games_reviewed) else None

        url = f"https://api.telegram.org/bot{token}/sendMessage"
        any_ok = False
        for chat in chats:
            payload = {
                "chat_id": chat,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            }
            if reply_markup:
                payload["reply_markup"] = json.dumps(reply_markup)

            resp = requests.post(url, json=payload, timeout=15)

            if resp.status_code == 200 and resp.json().get("ok"):
                print(f"[notifications] Telegram sent to {chat}")
                any_ok = True
                parlay_text = _format_parlay_message(card, show_bankroll=False)
                if parlay_text:
                    requests.post(
                        url,
                        json={"chat_id": chat, "text": parlay_text,
                              "parse_mode": "HTML", "disable_web_page_preview": True},
                        timeout=15,
                    )
            else:
                print(f"[notifications] Telegram API error for {chat}: {resp.status_code} \u2014 {resp.text[:300]}")

        if any_ok:
            _save_card_cache(card)
        return any_ok
    except Exception as exc:
        print(f"[notifications] Telegram error: {exc}")
        return False


def send_telegram_channel(card: dict) -> bool:
    """Send the daily card to the public channel — no bankroll shown."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    channel_id = os.environ.get("TELEGRAM_CHANNEL_ID")

    if not token or not channel_id:
        print("[notifications] TELEGRAM_CHANNEL_ID not set — skipping channel delivery")
        return False

    print(f"[notifications] Sending to channel {channel_id}...")

    picks = card.get("picks", [])
    games_reviewed = card.get("games_reviewed", [])
    reply_markup = _build_inline_keyboard(picks, games_reviewed) if (picks or games_reviewed) else None

    # Build short caption
    summary = card.get("summary", {})
    date    = card.get("date", "")
    caption = (
        f"⚾ <b>MONEYBALL AI — {date}</b>\n"
        f"{summary.get('total_picks', len(picks))} picks  ·  {summary.get('total_stake', '?')} staked\n"
        f"Tap any game below for full breakdown 👇"
    )

    try:
        text = _format_telegram_message(card, show_bankroll=False)
        url  = f"https://api.telegram.org/bot{token}/sendMessage"
        payload = {
            "chat_id":                channel_id,
            "text":                   text,
            "parse_mode":             "HTML",
            "disable_web_page_preview": True,
        }
        if reply_markup:
            payload["reply_markup"] = json.dumps(reply_markup)
        resp = requests.post(url, json=payload, timeout=15)

        if resp.status_code == 200 and resp.json().get("ok"):
            print("[notifications] Channel delivery successful")
            _save_card_cache(card)
            # Parlays as separate channel post
            parlay_text = _format_parlay_message(card, show_bankroll=False)
            if parlay_text:
                requests.post(
                    url,
                    json={"chat_id": channel_id, "text": parlay_text,
                          "parse_mode": "HTML", "disable_web_page_preview": True},
                    timeout=15,
                )
                print("[notifications] Channel parlay post sent")
            return True
        else:
            print(f"[notifications] Channel API error: {resp.status_code} — {resp.text[:300]}")
            return False
    except Exception as exc:
        print(f"[notifications] Channel error: {exc}")
        return False


# ---------------------------------------------------------------------------
# Telegram — callback handler (inline button presses)
# ---------------------------------------------------------------------------

def _format_reasoning_message(pick: dict, idx: int) -> str:
    """Build the detailed reasoning reply for a single pick."""
    rank = pick.get("rank", idx + 1)
    game = pick.get("game", "")
    side = pick.get("side", "")
    reasoning = pick.get("reasoning", "No reasoning available.")
    key_factors = pick.get("key_factors", [])

    lines = []
    lines.append(f"\U0001F4CA <b>#{rank} {game} \u2014 {side}</b>")
    lines.append("")
    lines.append(f"{reasoning}")

    if key_factors:
        lines.append("")
        lines.append("<b>Key Factors:</b>")
        for factor in key_factors:
            lines.append(f"\u2022 {factor}")

    return "\n".join(lines)


def run_callback_handler(
    bot_token: str = None,
    timeout: int = 30,
    poll_interval: float = 1.0,
    max_iterations: int = 0,
) -> None:
    """Poll Telegram for callback_query updates and reply with reasoning.

    Parameters
    ----------
    bot_token : str, optional
        Bot token; falls back to TELEGRAM_BOT_TOKEN env var.
    timeout : int
        Long-poll timeout in seconds sent to getUpdates.
    poll_interval : float
        Sleep between polls when a long-poll returns empty.
    max_iterations : int
        If > 0, stop after this many poll cycles (useful for testing).
        0 means run forever.
    """
    token = bot_token or os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        print("[notifications] TELEGRAM_BOT_TOKEN not set — cannot poll.")
        return

    base = f"https://api.telegram.org/bot{token}"
    offset = 0
    iteration = 0

    print("[notifications] Starting callback polling...")

    while True:
        if max_iterations > 0:
            iteration += 1
            if iteration > max_iterations:
                break

        try:
            resp = requests.get(
                f"{base}/getUpdates",
                params={
                    "offset": offset,
                    "timeout": timeout,
                    "allowed_updates": json.dumps(["callback_query", "message"]),
                },
                timeout=timeout + 10,
            )

            if resp.status_code != 200:
                print(f"[notifications] getUpdates error: {resp.status_code}")
                time.sleep(poll_interval)
                continue

            data = resp.json()
            if not data.get("ok"):
                print(f"[notifications] getUpdates not ok: {data}")
                time.sleep(poll_interval)
                continue

            results = data.get("result", [])

            for update in results:
                update_id = update.get("update_id", 0)
                offset = update_id + 1  # acknowledge this update

                # Handle plain text messages from Jeremy
                msg = update.get("message")
                if msg:
                    sender_id = str(msg.get("chat", {}).get("id", ""))
                    if sender_id in _private_chat_ids():
                        is_owner = (sender_id == str(os.environ.get("TELEGRAM_CHAT_ID", "")))
                        text = msg.get("text", "").strip()
                        if not text:
                            continue
                        cmd = text.split()[0].lower()
                        full_cmd = text.lower().strip()
                        if cmd == "/help":
                            _send_message(token, sender_id, _HELP_TEXT)
                        elif cmd == "/guide":
                            _send_message(token, sender_id, _GUIDE_TEXT)
                        elif cmd == "/record":
                            _send_message(token, sender_id, _fetch_record_text())
                        elif cmd == "/bankroll" and is_owner:
                            _send_message(token, sender_id, _fetch_bankroll_text())
                        elif cmd == "/bankroll" and not is_owner:
                            _send_message(token, sender_id, "⚾ Bankroll info is private.")
                        elif full_cmd in _SLASH_PROMPTS:
                            try:
                                from chat import ask as chat_ask
                                _send_typing(token, sender_id)
                                reply = chat_ask(sender_id, _SLASH_PROMPTS[full_cmd], is_owner=is_owner)
                                _send_message(token, sender_id, reply)
                            except Exception as exc:
                                print(f"[notifications] Slash command error: {exc}")
                                _send_message(token, sender_id, "Error reaching Claude — check logs.")
                        elif cmd == "/placed":
                            parsed = _parse_placed_command(text)
                            if not parsed:
                                _send_message(
                                    token, sender_id,
                                    "Usage: <code>/placed &lt;bet description&gt; at &lt;odds&gt;</code>\n\n"
                                    "Example: <code>/placed BOS ML at -135</code>\n"
                                    "I'll compare the model's original odds vs your placed odds and recompute the Kelly stake.",
                                )
                            else:
                                description, odds = parsed
                                try:
                                    from chat import ask as chat_ask
                                    _send_typing(token, sender_id)
                                    prompt = _format_placed_prompt(description, odds)
                                    reply = chat_ask(sender_id, prompt, is_owner=is_owner)
                                    _send_message(token, sender_id, reply)
                                except Exception as exc:
                                    print(f"[notifications] /placed error: {exc}")
                                    _send_message(token, sender_id, "Error reaching the AI — check logs.")
                        elif cmd == "/horses":
                            body = text.split(maxsplit=1)
                            slug = body[1].strip() if len(body) > 1 else ""
                            if not slug:
                                _send_message(
                                    token, sender_id,
                                    "Usage: <code>/horses &lt;slug&gt;</code>\n\n"
                                    "Example: <code>/horses kentucky-derby-2026</code>\n"
                                    "Ingest a card first via "
                                    "<code>python -m moneyball.horse_card ingest &lt;slug&gt; &lt;path&gt;</code>",
                                )
                            else:
                                try:
                                    from horse_card import score_saved_card
                                    result = score_saved_card(slug)
                                    if not result:
                                        _send_message(token, sender_id,
                                            f"No card found for slug '<code>{slug}</code>'.")
                                    else:
                                        _send_message(token, sender_id,
                                            f"<pre>{result['formatted']}</pre>")
                                except Exception as exc:
                                    print(f"[notifications] /horses error: {exc}")
                                    _send_message(token, sender_id,
                                        f"Error scoring card: {exc}")
                        elif cmd == "/derby":
                            # Convenience alias for the headline race
                            try:
                                from horse_card import score_saved_card
                                result = score_saved_card("kentucky-derby-2026")
                                if not result:
                                    _send_message(token, sender_id,
                                        "No Derby card stored yet. Ingest one first:\n"
                                        "<code>python -m moneyball.horse_card ingest "
                                        "kentucky-derby-2026 &lt;path&gt;</code>")
                                else:
                                    _send_message(token, sender_id,
                                        f"<pre>{result['formatted']}</pre>")
                            except Exception as exc:
                                print(f"[notifications] /derby error: {exc}")
                                _send_message(token, sender_id,
                                    f"Error scoring Derby: {exc}")
                        elif cmd == "/math":
                            body = text.split(maxsplit=1)
                            description = body[1].strip() if len(body) > 1 else ""
                            if not description:
                                _send_message(
                                    token, sender_id,
                                    "Usage: <code>/math &lt;bet description&gt;</code>\n\n"
                                    "Example: <code>/math BOS ML</code> — full math breakdown of a pick.",
                                )
                            else:
                                try:
                                    from chat import ask as chat_ask
                                    _send_typing(token, sender_id)
                                    prompt = _format_math_prompt(description)
                                    reply = chat_ask(sender_id, prompt, is_owner=is_owner)
                                    _send_message(token, sender_id, reply)
                                except Exception as exc:
                                    print(f"[notifications] /math error: {exc}")
                                    _send_message(token, sender_id, "Error reaching the AI — check logs.")
                        elif not text.startswith("/"):
                            try:
                                from chat import ask as chat_ask
                                _send_typing(token, sender_id)
                                reply = chat_ask(sender_id, text, is_owner=is_owner)
                                _send_message(token, sender_id, reply)
                            except Exception as exc:
                                print(f"[notifications] Chat error: {exc}")
                                _send_message(token, sender_id, "Error reaching Claude — check logs.")
                    continue

                cb = update.get("callback_query")
                if not cb:
                    continue

                callback_id = cb.get("id")
                cb_data = cb.get("data", "")
                chat_id = cb.get("message", {}).get("chat", {}).get("id")

                if not (cb_data.startswith("reason_") or cb_data.startswith("game_")):
                    # Not ours — acknowledge and skip
                    _answer_callback(token, callback_id)
                    continue

                try:
                    item_idx = int(cb_data.split("_", 1)[1])
                except (ValueError, IndexError):
                    _answer_callback(token, callback_id)
                    continue

                # Look up the cached card
                card = _load_card_cache()
                if not card:
                    _answer_callback(token, callback_id, text="No card data available.")
                    continue

                if cb_data.startswith("reason_"):
                    picks = card.get("picks", [])
                    if item_idx < 0 or item_idx >= len(picks):
                        _answer_callback(token, callback_id, text="Pick not found.")
                        continue
                    pick = picks[item_idx]
                    msg_text = _format_reasoning_message(pick, item_idx)
                else:
                    # game_ callback — serve full game review
                    games = card.get("games_reviewed", [])
                    if item_idx < 0 or item_idx >= len(games):
                        _answer_callback(token, callback_id, text="Game not found.")
                        continue
                    g = games[item_idx]
                    grade = g.get("grade", 0)
                    grade_str = "PASS" if grade == 0 else f"{grade}u"
                    factors = g.get("top_factors", [])
                    factor_lines = "\n".join(f"• {f.get('label', f) if isinstance(f, dict) else f}" for f in factors)
                    msg_text = (
                        f"📊 <b>{g.get('game','')}  [{grade_str}]</b>\n\n"
                        f"Confidence: <b>{g.get('confidence',0)}%</b>\n"
                        f"{g.get('away_abbr','')} win prob: {round(g.get('away_win_prob',0.5)*100)}%  |  "
                        f"{g.get('home_abbr','')} win prob: {round(g.get('home_win_prob',0.5)*100)}%\n"
                        f"Predicted total: {g.get('predicted_total','—')}\n\n"
                        f"{g.get('reasoning','No analysis available.')}"
                        + (f"\n\n<b>Key Factors:</b>\n{factor_lines}" if factor_lines else "")
                    )

                # Dismiss the loading spinner
                _answer_callback(token, callback_id)

                # Send the reasoning as a new message
                if chat_id:
                    _send_message(token, chat_id, msg_text)

            if not results:
                time.sleep(poll_interval)

        except requests.exceptions.Timeout:
            # Long-poll timed out with no updates — normal, just retry
            continue
        except Exception as exc:
            print(f"[notifications] Polling error: {exc}")
            time.sleep(poll_interval)


def _answer_callback(token: str, callback_id: str, text: str = None) -> None:
    """Call answerCallbackQuery to dismiss the loading spinner."""
    url = f"https://api.telegram.org/bot{token}/answerCallbackQuery"
    payload = {"callback_query_id": callback_id}
    if text:
        payload["text"] = text
    try:
        requests.post(url, json=payload, timeout=10)
    except Exception as exc:
        print(f"[notifications] answerCallbackQuery error: {exc}")


def _send_typing(token: str, chat_id) -> None:
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendChatAction",
            json={"chat_id": chat_id, "action": "typing"},
            timeout=5,
        )
    except Exception:
        pass


def _send_message(token: str, chat_id, text: str) -> None:
    """Send a plain HTML message to a chat."""
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        resp = requests.post(url, json=payload, timeout=15)
        if resp.status_code != 200 or not resp.json().get("ok"):
            print(f"[notifications] sendMessage error: {resp.status_code} \u2014 {resp.text[:300]}")
    except Exception as exc:
        print(f"[notifications] sendMessage error: {exc}")


# ---------------------------------------------------------------------------
# Background polling entry point
# ---------------------------------------------------------------------------

def start_bot_polling(bot_token: str = None) -> None:
    """Entry point for a systemd service or cron wrapper.

    Runs the callback handler in an infinite loop, restarting on unexpected
    exits with a brief cooldown.
    """
    print("[notifications] Bot polling service starting...")
    while True:
        try:
            run_callback_handler(bot_token=bot_token)
        except KeyboardInterrupt:
            print("[notifications] Polling stopped by user.")
            break
        except Exception as exc:
            print(f"[notifications] Handler crashed: {exc}. Restarting in 5 s...")
            time.sleep(5)


# ---------------------------------------------------------------------------
# Twilio SMS
# ---------------------------------------------------------------------------

def _format_sms_message(card: dict) -> str:
    """Format the card dict into a concise SMS message (max 1600 chars)."""
    card_date = card.get("date", "Unknown")
    bankroll_info = card.get("bankroll", {})
    bankroll_amount = bankroll_info.get("current", 0)
    mode = card.get("mode", "paper")
    picks = card.get("picks", [])
    summary = card.get("summary", {})

    lines = []
    lines.append(f"MONEYBALL AI {card_date}")
    lines.append(f"${bankroll_amount:.2f} | {mode}")
    lines.append("")

    if not picks and not card.get("parlays", []):
        lines.append("No plays today. Model found no edges above threshold.")
        return "\n".join(lines)

    for p in picks:
        rank = p.get("rank", "?")
        game = p.get("game", "")
        side = p.get("side", "")
        odds = p.get("odds", "")
        units = p.get("units", 0)
        stake = p.get("stake", "$0.00")
        lines.append(f"#{rank} {game}: {side} ({odds}) {units}u/{stake}")

    for p in card.get("parlays", []):
        odds = p.get("odds", "")
        stake = p.get("stake", "$0.00")
        legs = p.get("legs", [])
        leg_str = ", ".join(str(l) for l in legs) if legs else ""
        lines.append(f"PARLAY ({odds}) {stake}: {leg_str}")

    lines.append("")
    total_picks = summary.get("total_picks", 0)
    total_stake = summary.get("total_stake", "$0.00")
    lines.append(f"Total: {total_picks} picks {total_stake}")

    msg = "\n".join(lines)

    # Truncate to 1600 chars (Twilio SMS limit) with ellipsis if needed
    if len(msg) > 1600:
        msg = msg[:1597] + "..."

    return msg


def send_sms(card: dict, to_number: str = None) -> bool:
    """Send the daily card via Twilio SMS.

    Uses environment variables TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN,
    TWILIO_FROM_NUMBER, TWILIO_TO_NUMBER.  `to_number` overrides TWILIO_TO_NUMBER.
    Returns True on success, False on failure.
    """
    sid = os.environ.get("TWILIO_ACCOUNT_SID")
    auth_token = os.environ.get("TWILIO_AUTH_TOKEN")
    from_number = os.environ.get("TWILIO_FROM_NUMBER")
    to_num = to_number or os.environ.get("TWILIO_TO_NUMBER")

    if not all([sid, auth_token, from_number, to_num]):
        print("[notifications] Twilio credentials missing (TWILIO_ACCOUNT_SID / TWILIO_AUTH_TOKEN / TWILIO_FROM_NUMBER / TWILIO_TO_NUMBER)")
        return False

    print("[notifications] Sending SMS...")

    try:
        body = _format_sms_message(card)
        url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
        payload = {
            "To": to_num,
            "From": from_number,
            "Body": body,
        }
        resp = requests.post(url, data=payload, auth=(sid, auth_token), timeout=15)

        if resp.status_code in (200, 201):
            print("[notifications] SMS sent successfully")
            return True
        else:
            print(f"[notifications] Twilio API error: {resp.status_code} \u2014 {resp.text[:300]}")
            return False
    except Exception as exc:
        print(f"[notifications] SMS error: {exc}")
        return False


# ---------------------------------------------------------------------------
# Results briefing
# ---------------------------------------------------------------------------

def _query_cumulative_record() -> dict:
    """Pull all-time W-L-P and P&L directly from the picks table."""
    try:
        import sqlite3 as _sqlite3
        from config import DB_PATH
        conn = _sqlite3.connect(DB_PATH)
        row = conn.execute(
            """SELECT
                 sum(case when result='won'  then 1 else 0 end) as w,
                 sum(case when result='lost' then 1 else 0 end) as l,
                 sum(case when result='push' then 1 else 0 end) as p,
                 sum(case when result='won'  then actual_payout-stake else 0 end)
               - sum(case when result='lost' then stake else 0 end) as net_pnl
             FROM picks WHERE result IN ('won','lost','push')"""
        ).fetchone()
        bankroll_row = conn.execute(
            "SELECT ending_balance FROM bankroll ORDER BY date DESC LIMIT 1"
        ).fetchone()
        start_row = conn.execute(
            "SELECT starting_balance FROM bankroll ORDER BY date ASC LIMIT 1"
        ).fetchone()
        conn.close()
        return {
            "w": row[0] or 0, "l": row[1] or 0, "p": row[2] or 0,
            "net_pnl": round(row[3] or 0, 2),
            "current_bal": round(bankroll_row[0], 2) if bankroll_row else None,
            "start_bal": round(start_row[0], 2) if start_row else 300.0,
        }
    except Exception:
        return {"w": 0, "l": 0, "p": 0, "net_pnl": 0.0, "current_bal": None, "start_bal": 300.0}


def send_results_briefing(settlement: dict) -> bool:
    """Send yesterday's settlement results to Telegram.

    settlement dict keys:
      game_date, wins, losses, pushes, net_pnl, picks (list of dicts with
      side, bet_type, result, profit fields), model_health (dict by bet_type).
    """
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chats = _private_chat_ids()
    if not token or not chats:
        print("[notifications] Telegram credentials missing — skipping results briefing")
        return False

    game_date  = settlement.get("game_date", "Yesterday")
    wins       = settlement.get("wins", 0)
    losses     = settlement.get("losses", 0)
    pushes     = settlement.get("pushes", 0)
    net_pnl    = settlement.get("net_pnl", 0.0)
    picks      = settlement.get("picks", [])
    health     = settlement.get("model_health", {})

    cum = _query_cumulative_record()

    SEP = "━━━━━━━━━━━━━━━━━━━━"
    sign = "+" if net_pnl >= 0 else ""
    record = f"{wins}W-{losses}L" + (f"-{pushes}P" if pushes else "")

    lines = [
        f"📊 <b>MONEYBALL AI — YESTERDAY'S RESULTS</b>",
        f"⚾ {game_date}",
        "",
    ]

    for p in picks:
        result = p.get("result", "")
        icon   = "✅" if result == "won" else ("❌" if result == "lost" else "➡️")
        label  = "WIN" if result == "won" else ("LOSS" if result == "lost" else "PUSH")
        profit = p.get("profit", 0.0)
        psign  = "+" if profit >= 0 else ""
        lines.append(SEP)
        lines.append(f"{icon} <b>{label}</b>  ·  {p.get('game','')}  —  {p.get('side','')}")
        context = p.get("post_mortem") or p.get("reasoning", "")
        lines.append(f"<i>{context}  ·  {psign}${abs(profit):.2f}</i>")

    lines += [
        "",
        SEP,
        f"📈 <b>Day: {record} | Net: {sign}${abs(net_pnl):.2f}</b>",
    ]

    # Cumulative project record
    cum_record = f"{cum['w']}W-{cum['l']}L" + (f"-{cum['p']}P" if cum['p'] else "")
    cum_sign = "+" if cum['net_pnl'] >= 0 else ""
    cum_bal_str = ""
    if cum["current_bal"] is not None:
        bal_change = cum["current_bal"] - cum["start_bal"]
        bal_sign = "+" if bal_change >= 0 else ""
        cum_bal_str = f"  |  💰 ${cum['start_bal']:.0f} → ${cum['current_bal']:.2f} ({bal_sign}${bal_change:.2f})"
    lines += [
        SEP,
        f"📊 <b>Project: {cum_record} | P&amp;L: {cum_sign}${abs(cum['net_pnl']):.2f}{cum_bal_str}</b>",
    ]

    if health:
        lines += ["", "<b>14-Day Model Health:</b>"]
        flags = []
        for bt, rec in sorted(health.items()):
            total = rec["w"] + rec["l"]
            if total == 0:
                continue
            wr = int(rec["w"] / total * 100)
            pnl_sign = "+" if rec.get("pnl", 0) >= 0 else ""
            lines.append(f"  {bt:14s} {rec['w']}W-{rec['l']}L ({wr}%)  ·  {pnl_sign}${abs(rec.get('pnl',0)):.2f}")
            if rec["l"] >= 2 and wr < 40:
                flags.append(bt)
        if flags:
            lines.append(f"  ⚠️ <i>Watch: {', '.join(flags)} underperforming</i>")

    lines.append("")
    lines.append("Today's picks will follow at 9:30 AM ET 👇")

    text = "\n".join(lines)
    try:
        any_ok = False
        for chat in chats:
            resp = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat, "text": text, "parse_mode": "HTML",
                      "disable_web_page_preview": True},
                timeout=15,
            )
            if resp.status_code == 200 and resp.json().get("ok"):
                any_ok = True
            else:
                print(f"[notifications] Results briefing FAILED for {chat}: {resp.status_code} — {resp.text[:200]}")
        print(f"[notifications] Results briefing {'sent' if any_ok else 'FAILED'}")
        return any_ok
    except Exception as exc:
        print(f"[notifications] Results briefing error: {exc}")
        return False


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------

def send_live_alert(edges: list, suppress_low: bool = True) -> bool:
    """Push live in-game betting edges to Telegram (private chat only — not channel)."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chats = _private_chat_ids()
    if not token or not chats:
        print("[notifications] Telegram credentials missing — skipping live alert")
        return False
    if not edges:
        return False

    # Optionally skip low-confidence edges
    sendable = [e for e in edges if not (suppress_low and e.get("confidence_level") == "low")]
    if not sendable:
        return False

    SEP = "━━━━━━━━━━━━━━━━━━━━"
    conf_icon = {"high": "🔴", "medium": "🟡", "low": "⚪"}
    lines = [f"⚡ <b>MONEYBALL — LIVE EDGE ALERT</b>", ""]

    for e in sendable:
        label   = e.get("game_label", "?")
        side    = e.get("home_abbr") if e.get("side") == "home" else e.get("away_abbr", "?")
        inning  = e.get("inning", "?")
        score   = e.get("score", "?")
        edge    = round(e.get("edge_pct", 0) * 100, 1)
        conf    = e.get("confidence_level", "medium")
        adj_p   = round(e.get("adjusted_prob", 0) * 100)
        imp_p   = round(e.get("score_implied_prob", 0) * 100)
        icon    = conf_icon.get(conf, "⚪")

        lines += [
            SEP,
            f"{icon} <b>{label}  ·  {side} ML LIVE</b>",
            f"📍 Score {score}  ·  Inning {inning}",
            f"📊 Model {adj_p}%  vs  Implied {imp_p}%  ·  <b>{edge}% edge</b>",
        ]
        for sig in e.get("pitcher_signals", [])[:2]:
            lines.append(f"⚾ {sig.get('detail','')[:100]}")
        lines.append("")

    lines.append(SEP)
    lines.append(f"🔔 <i>{len(sendable)} live edge(s) — check your sportsbook now</i>")

    text = "\n".join(lines)
    try:
        any_ok = False
        for chat in chats:
            resp = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat, "text": text, "parse_mode": "HTML",
                      "disable_web_page_preview": True},
                timeout=15,
            )
            if resp.status_code == 200 and resp.json().get("ok"):
                any_ok = True
        print(f"[notifications] Live alert {'sent' if any_ok else 'FAILED'} ({len(sendable)} edges)")
        return any_ok
    except Exception as exc:
        print(f"[notifications] Live alert error: {exc}")
        return False


def send_private_alert(text: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    for chat_id in _private_chat_ids():
        _send_message(token, chat_id, text)


def send_all(card: dict) -> dict:
    """Send the card via all configured notification channels.

    Returns dict with boolean results, e.g. {"telegram": True, "channel": True}.
    """
    return {
        "telegram": send_telegram(card),
        "channel": send_telegram_channel(card),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Moneyball AI Notifications")
    parser.add_argument(
        "--poll",
        action="store_true",
        help="Start polling for inline-button callbacks instead of sending a card.",
    )
    args = parser.parse_args()

    if args.poll:
        start_bot_polling()
    else:
        import sqlite3
        from datetime import date
        from config import DB_PATH

        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT card_json FROM daily_cards WHERE card_date = ?",
            (date.today().isoformat(),),
        ).fetchone()
        conn.close()

        if row:
            card = json.loads(row["card_json"])
            result = send_all(card)
            print(f"Notifications sent: {result}")
        else:
            print("No card for today")
