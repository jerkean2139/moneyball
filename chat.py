"""Moneyball AI — Claude conversational chat module.

Provides ask(chat_id, user_text) -> str backed by claude-sonnet-4-6.
System prompt is rebuilt on each call with today's card, 14-day model
health, and current bankroll injected as context.
Conversation history is kept in memory (rolling 20 messages per chat_id).
"""
import os
import sys
import json
import sqlite3
from datetime import date, datetime, timezone, timedelta
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(__file__))
from config import DB_PATH

ET = ZoneInfo("America/New_York")  # DST-aware

CARD_CACHE_PATH = "/tmp/moneyball_last_card.json"
MAX_TOKENS   = 600
MAX_HISTORY  = 20
OLLAMA_URL   = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("MONEYBALL_MODEL", "qwen3:30b-a3b")


def _ensure_history_table(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)
    conn.commit()


def _load_history(chat_id: str) -> list[dict]:
    try:
        conn = sqlite3.connect(DB_PATH)
        _ensure_history_table(conn)
        rows = conn.execute(
            """SELECT role, content FROM chat_history
               WHERE chat_id = ?
               ORDER BY id DESC LIMIT ?""",
            (chat_id, MAX_HISTORY),
        ).fetchall()
        conn.close()
        return [{"role": r[0], "content": r[1]} for r in reversed(rows)]
    except Exception:
        return []


def _save_history(chat_id: str, role: str, content: str) -> None:
    try:
        conn = sqlite3.connect(DB_PATH)
        _ensure_history_table(conn)
        conn.execute(
            "INSERT INTO chat_history (chat_id, role, content) VALUES (?, ?, ?)",
            (chat_id, role, content),
        )
        conn.execute(
            """DELETE FROM chat_history WHERE chat_id = ? AND id NOT IN (
               SELECT id FROM chat_history WHERE chat_id = ?
               ORDER BY id DESC LIMIT ?)""",
            (chat_id, chat_id, MAX_HISTORY * 2),
        )
        conn.commit()
        conn.close()
    except Exception as exc:
        print(f"[chat] Failed to save history: {exc}")


# ── Context helpers ───────────────────────────────────────────────────────────

def _fetch_todays_card() -> dict | None:
    today = date.today().isoformat()
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT card_json FROM daily_cards WHERE card_date = ?", (today,)
        ).fetchone()
        conn.close()
        if row:
            return json.loads(row["card_json"])
    except Exception:
        pass
    try:
        with open(CARD_CACHE_PATH) as fh:
            return json.load(fh)
    except Exception:
        return None


def _fetch_14day_health(conn: sqlite3.Connection) -> dict:
    rows = conn.execute(
        """SELECT bet_type, result, stake, actual_payout
           FROM picks
           WHERE game_date >= date('now', '-14 days')
             AND result IN ('won','lost','push')"""
    ).fetchall()
    health: dict = {}
    for r in rows:
        bt = r["bet_type"]
        health.setdefault(bt, {"w": 0, "l": 0, "p": 0, "pnl": 0.0, "staked": 0.0})
        health[bt]["staked"] += r["stake"]
        if r["result"] == "won":
            health[bt]["w"] += 1
            health[bt]["pnl"] += (r["actual_payout"] or 0) - r["stake"]
        elif r["result"] == "lost":
            health[bt]["l"] += 1
            health[bt]["pnl"] -= r["stake"]
        else:
            health[bt]["p"] += 1
    return health


def _fetch_alltime_health(conn: sqlite3.Connection) -> dict:
    """Same shape as _fetch_14day_health but across the entire picks table.

    Use this so the model has long-term track record for context, not just
    the most recent two weeks. Mirrors the 14-day shape so prompt-building
    code stays simple.
    """
    rows = conn.execute(
        """SELECT bet_type, result, stake, actual_payout, units
           FROM picks WHERE result IN ('won','lost','push')"""
    ).fetchall()
    health: dict = {}
    for r in rows:
        bt = r["bet_type"]
        health.setdefault(bt, {
            "w": 0, "l": 0, "p": 0, "pnl": 0.0, "staked": 0.0, "units": 0.0,
        })
        health[bt]["staked"] += r["stake"]
        u = r["units"] or 0
        if r["result"] == "won":
            health[bt]["w"] += 1
            health[bt]["pnl"] += (r["actual_payout"] or 0) - r["stake"]
            health[bt]["units"] += u
        elif r["result"] == "lost":
            health[bt]["l"] += 1
            health[bt]["pnl"] -= r["stake"]
            health[bt]["units"] -= u
        else:
            health[bt]["p"] += 1
    return health


def _format_health(health: dict, label: str) -> str:
    """Render a health dict as a leaderboard-style block for the system prompt."""
    if not health:
        return f"  No {label} data available."
    lines = []
    total_w = total_l = total_p = 0
    total_pnl = 0.0
    for bt, rec in sorted(health.items()):
        w, l, p = rec["w"], rec["l"], rec["p"]
        total = w + l
        wp = f"{w / total * 100:.0f}%" if total > 0 else "n/a"
        flag = " ⚠️" if total >= 5 and w / max(total, 1) < 0.45 else ""
        units = rec.get("units", 0)
        unit_str = f" {units:+.1f}u" if units else ""
        lines.append(
            f"  {bt:14s} {w}W-{l}L-{p}P ({wp})  ${rec['pnl']:+.2f}{unit_str}{flag}"
        )
        total_w += w
        total_l += l
        total_p += p
        total_pnl += rec["pnl"]
    overall_total = total_w + total_l
    overall_wp = f"{total_w / overall_total * 100:.0f}%" if overall_total else "n/a"
    lines.append(
        f"  {'overall':14s} {total_w}W-{total_l}L-{total_p}P ({overall_wp})  "
        f"${total_pnl:+.2f}"
    )
    return "\n".join(lines)


def _fetch_bankroll(conn: sqlite3.Connection) -> dict:
    try:
        row = conn.execute(
            "SELECT ending_balance, mode, date FROM bankroll ORDER BY date DESC LIMIT 1"
        ).fetchone()
        if row:
            return {"current": row["ending_balance"], "mode": row["mode"], "date": row["date"]}
    except Exception:
        pass
    return {"current": 300.0, "mode": "paper", "date": "unknown"}


def _parse_game_utc(iso: str) -> datetime | None:
    """Parse ISO UTC game time string to a timezone-aware UTC datetime."""
    if not iso:
        return None
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except Exception:
        return None


def _fmt_et(iso: str) -> str:
    """Convert UTC ISO game time to Eastern time label, e.g. '7:05 PM ET'."""
    dt = _parse_game_utc(iso)
    if not dt:
        return ""
    et = dt.astimezone(ET)
    return et.strftime("%-I:%M %p ET")


# Statuses that mean the game hasn't started yet
_NOT_STARTED = {
    "scheduled", "pre-game", "warmup", "delayed", "delayed start",
    "preview", "postponed", "suspended",
}

def _game_has_started(game_id: int, game_time: str, now_utc: datetime) -> bool:
    """Return True if game is actually in progress or final.
    Uses live DB status — handles delayed games correctly."""
    try:
        conn = sqlite3.connect(DB_PATH)
        row = conn.execute("SELECT status FROM games WHERE game_id=?", (game_id,)).fetchone()
        conn.close()
        if row and row[0]:
            return row[0].lower() not in _NOT_STARTED
    except Exception:
        pass
    # Fall back to time comparison if no DB status
    dt = _parse_game_utc(game_time)
    return bool(dt and dt < now_utc)


_MATH_PRIMER = """
=== MATH YOU CAN DO ON DEMAND ===
You can do these calculations whenever the user asks. Always show the
arithmetic so they can verify it.

Implied probability from American odds:
  if odds < 0:  implied = |odds| / (|odds| + 100)
  if odds > 0:  implied = 100 / (odds + 100)
  Example: -110 → 52.4% · -125 → 55.6% · +150 → 40%

Edge: model_prob - implied_prob (in percentage points)

Payout per $1 staked:
  -110: $0.91   -125: $0.80   +150: $1.50

EV per $1 = true_prob × payout - (1 - true_prob)
Fair price from a probability:
  if prob ≥ 0.5: -prob/(1-prob) × 100        (negative)
  if prob < 0.5: (1-prob)/prob × 100         (positive)

Kelly stake (fractional, the model uses 20% Kelly):
  full_kelly = (b × p - q) / b   where b = payout/$1
  fractional = full_kelly × 0.20
  stake      = fractional × bankroll, capped at $25/bet

LINE COMPARISON (model vs MGM / your sportsbook):
When the user took the bet at a worse line than the model fired at:
  - Compute edge at both lines
  - Edge retained = placed_edge / model_edge
  - EV per $1 dropped from {ev_model} to {ev_placed}
  - If placed_edge < 5%, the bet is no longer +EV — call it out
  - Recompute Kelly at the placed odds — that's their TRUE unit size now
""".strip()


def _build_system_prompt(card: dict | None, health: dict, bankroll: dict,
                        is_owner: bool = True,
                        alltime_health: dict | None = None) -> str:
    today = date.today().strftime("%B %d, %Y")
    mode = bankroll.get("mode", "paper")
    br = bankroll.get("current", 300.0)

    # Current ET time for filtering
    now_utc = datetime.now(timezone.utc)
    now_et = now_utc.astimezone(ET)
    now_et_str = now_et.strftime("%-I:%M %p ET")

    # Picks section — split into upcoming vs already started
    # Props are excluded here — they're discussed in the separate noon Props post
    if card and card.get("picks"):
        upcoming, started = [], []
        for p in card["picks"]:
            # Skip props — they get their own post and don't belong in parlays
            if (p.get("bet_type") or "").lower() in ("prop", "player prop"):
                continue
            raw_time = p.get("time", "")
            game_dt = _parse_game_utc(raw_time)
            et_label = _fmt_et(raw_time) if raw_time else ""
            line = (
                f"  {p.get('game','')} {et_label} — {p.get('side','')} "
                f"({p.get('odds','')}) | {p.get('confidence',0)}% conf | "
                f"{p.get('edge','?')} edge | {p.get('units',0)}u"
            )
            game_id = p.get("game_id") or p.get("id")
            if _game_has_started(game_id, raw_time, now_utc):
                started.append(f"  [STARTED] {line.strip()}")
            else:
                upcoming.append(line)

        parts = []
        if upcoming:
            parts.append("UPCOMING PICKS (model found edge — available to bet):\n" + "\n".join(upcoming))
        if started:
            parts.append("ALREADY STARTED (do NOT include in parlays):\n" + "\n".join(started))

        # Add all reviewed games so Claude can discuss any team intelligently
        # Pre-build a status lookup by team abbreviation from the live games table
        try:
            _gc = sqlite3.connect(DB_PATH)
            _gc.row_factory = sqlite3.Row
            status_rows = _gc.execute(
                """SELECT g.game_id, g.status, g.game_time,
                          ht.abbreviation as home, at.abbreviation as away
                   FROM games g
                   JOIN teams ht ON ht.team_id=g.home_team_id
                   JOIN teams at ON at.team_id=g.away_team_id
                   WHERE g.game_date=?""",
                (date.today().isoformat(),)
            ).fetchall()
            _gc.close()
            _status_by_team = {}
            for sr in status_rows:
                _status_by_team[sr["home"]] = sr["status"]
                _status_by_team[sr["away"]] = sr["status"]
        except Exception:
            _status_by_team = {}

        reviewed = card.get("games_reviewed", [])
        if reviewed:
            review_upcoming, review_started = [], []
            for g in reviewed:
                raw_t = g.get("time", "")
                # Use live status from DB via team abbreviation
                home_a = g.get("home_abbr", "")
                status = _status_by_team.get(home_a) or _status_by_team.get(g.get("away_abbr", ""), "")
                if status:
                    has_started = status.lower() not in _NOT_STARTED
                else:
                    has_started = bool(_parse_game_utc(raw_t) and _parse_game_utc(raw_t) < now_utc)
                et_lbl = _fmt_et(raw_t) if raw_t else ""
                hw = round(g.get("home_win_prob", 0.5) * 100)
                aw = round(g.get("away_win_prob", 0.5) * 100)
                active = ", ".join(g.get("active_picks", [])) or "no model edge"
                line = (
                    f"  {g.get('game','')} {et_lbl} — "
                    f"{g.get('away_abbr','')} {aw}% vs {g.get('home_abbr','')} {hw}%  "
                    f"({g.get('confidence',0)}% conf)  picks: {active}"
                )
                if has_started:
                    review_started.append(f"  [STARTED]{line.strip()}")
                else:
                    review_upcoming.append(line)

            if review_upcoming:
                parts.append("ALL UPCOMING GAMES (model probabilities for all — use these if asked about any team):\n" + "\n".join(review_upcoming))
            if review_started:
                parts.append("GAMES ALREADY IN PROGRESS:\n" + "\n".join(review_started))

        picks_text = "\n\n".join(parts) if parts else "All games for today have already started."
    elif card:
        top_games = sorted(
            card.get("games_reviewed", []),
            key=lambda g: g.get("confidence", 0),
            reverse=True
        )[:5]
        if top_games:
            lines = ["No plays today — top games by confidence:"]
            for g in top_games:
                lines.append(
                    f"  {g.get('game','')} — {g.get('confidence',0)}% conf | "
                    f"{g.get('away_abbr','')} {round(g.get('away_win_prob',0.5)*100)}% "
                    f"vs {g.get('home_abbr','')} {round(g.get('home_win_prob',0.5)*100)}%"
                )
            picks_text = "\n".join(lines)
        else:
            picks_text = "No card data available."
    else:
        picks_text = "No card data available for today."

    # Health sections — both 14-day rolling and all-time so the user can
    # see whether the recent two weeks are an outlier.
    health_text = _format_health(health, "14-day")
    alltime_text = _format_health(alltime_health or {}, "all-time")

    bankroll_line = f"Bankroll: ${br:.2f} ({mode} mode)." if is_owner else ""

    return f"""You are Moneyball AI, an expert MLB betting advisor. {bankroll_line}

Today is {today}. Current time: {now_et_str}.

YOUR ROLE: Expert MLB handicapper. Answer immediately using only the card data below.

HARD RULES:
- ONLY discuss picks that appear in the card below. Never suggest, mention, or analyze any game not listed here — even if you know it's being played today.
- NEVER ask for lines, odds, or any data the user hasn't given you. Everything you need is here.
- PARLAY: Only use UPCOMING picks. Never include [STARTED] games. Never include props in parlays — straight bets (ML, F5 ML, totals, run lines) only.
- Always show ET start times when building parlays so the user knows what's still available.
- If all games have started, say so clearly.
- When the user gives you a placed-bet line (e.g. "I got -125 on MGM"),
  always show the edge gap: model edge vs placed edge, EV per $1 dropped,
  and recompute Kelly stake at the worse line. Show the arithmetic.

ANTI-HALLUCINATION RULES (critical — the user has flagged invented trends as a problem):
- DO NOT invent trends, streaks, or storylines that aren't explicitly in the data above. Phrases like "home bullpen streak", "back-to-back run support", "lineup rolling at home", or any narrative not derivable from the listed factors are FORBIDDEN.
- The only "streak" data you have is in the factor labels — e.g. "Home team hot (last 7 overall)". That's the team's last 7 games combined (home + away), not a home-specific streak. Repeat the label exactly; do NOT extrapolate to home-only or bullpen-specific claims.
- If you don't have a fact in the card data to back a statement, don't make the statement. Stick to the factors and probabilities listed.
- Reasoning text per pick is the source of truth. If you need to explain "why" beyond what's there, say "the model isn't showing the underlying detail" rather than inventing one.

FORMAT: Under 300 words. Short paragraphs. Sharp and direct.

=== TODAY'S CARD — {now_et_str} ===
{picks_text}

=== 14-DAY MODEL HEALTH (rolling) ===
{health_text}

=== ALL-TIME MODEL HEALTH ===
{alltime_text}

{_MATH_PRIMER}"""


# ── Chat class (Ollama backend) ───────────────────────────────────────────────

import requests as _requests

class MoneyballChat:
    def ask(self, chat_id: str, user_text: str, is_owner: bool = True) -> str:
        chat_id = str(chat_id)
        try:
            conn = sqlite3.connect(DB_PATH)
            conn.row_factory = sqlite3.Row
            card     = _fetch_todays_card()
            health   = _fetch_14day_health(conn)
            alltime  = _fetch_alltime_health(conn)
            bankroll = _fetch_bankroll(conn)
            conn.close()
        except Exception as exc:
            print(f"[chat] DB error building context: {exc}")
            card, health, alltime = None, {}, {}
            bankroll = {"current": 300.0, "mode": "paper"}

        system_prompt = _build_system_prompt(
            card, health, bankroll,
            is_owner=is_owner, alltime_health=alltime,
        )

        history = _load_history(chat_id)
        _save_history(chat_id, "user", user_text)

        # Build messages for Ollama (OpenAI-compatible format)
        messages = [{"role": "system", "content": system_prompt}]
        messages += history[-MAX_HISTORY:]
        messages.append({"role": "user", "content": user_text})

        try:
            resp = _requests.post(
                f"{OLLAMA_URL}/v1/chat/completions",
                json={
                    "model":    OLLAMA_MODEL,
                    "messages": messages,
                    "stream":   False,
                    "options":  {"num_predict": MAX_TOKENS, "temperature": 0.7},
                },
                timeout=90,
            )
            resp.raise_for_status()
            reply = resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            print(f"[chat] Ollama error: {exc}")
            return "Couldn't reach the AI right now — check that Ollama is running."

        _save_history(chat_id, "assistant", reply)
        return reply


_chat_instance = MoneyballChat()


def ask(chat_id: str, user_text: str, is_owner: bool = True) -> str:
    return _chat_instance.ask(chat_id, user_text, is_owner=is_owner)
