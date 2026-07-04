#!/usr/bin/env python3
"""Pre-game lineup alert checker.

Run every 15 min via cron during game hours. For each today's pending pick,
checks whether the starting pitcher has changed from the model's expected
starter, or is TBD within 60 min of first pitch. Sends Telegram alert once
per game to all private chat IDs.
"""
import sys, os, json, sqlite3
from datetime import date, datetime, timezone, timedelta
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(__file__))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

import statsapi
from config import DB_PATH
from notifications import send_private_alert

ET = ZoneInfo("America/New_York")  # DST-aware
ALERT_CACHE = f"/tmp/moneyball_alerts_{date.today().isoformat()}.json"


def _load_alerted() -> set:
    try:
        with open(ALERT_CACHE) as fh:
            return set(json.load(fh))
    except Exception:
        return set()


def _save_alerted(alerted: set) -> None:
    try:
        with open(ALERT_CACHE, "w") as fh:
            json.dump(list(alerted), fh)
    except Exception:
        pass


def _player_name(conn: sqlite3.Connection, player_id: int) -> str | None:
    if not player_id:
        return None
    row = conn.execute("SELECT name FROM players WHERE player_id = ?", (player_id,)).fetchone()
    return row["name"] if row else None


def _name_matches(expected_name: str | None, probable: str) -> bool:
    if not expected_name or not probable or probable.strip() == "":
        return False
    exp_last = expected_name.split()[-1].lower()
    prob_last = probable.split()[-1].lower()
    return exp_last == prob_last


def run_alerts():
    today = date.today().isoformat()
    now_et = datetime.now(ET)

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    rows = conn.execute("""
        SELECT DISTINCT
            g.game_id, g.game_time, g.home_starter_id, g.away_starter_id,
            g.home_team_id, g.away_team_id,
            ht.abbreviation as home, at.abbreviation as away
        FROM picks p
        JOIN games g ON g.game_id = p.game_id
        JOIN teams ht ON ht.team_id = g.home_team_id
        JOIN teams at ON at.team_id = g.away_team_id
        WHERE p.game_date = ? AND p.result = 'pending'
    """, (today,)).fetchall()

    if not rows:
        print("[alerts] No pending picks today.")
        conn.close()
        return

    try:
        schedule = statsapi.schedule(date=today, sportId=1)
    except Exception as exc:
        print(f"[alerts] statsapi error: {exc}")
        conn.close()
        return

    mlb_by_teams = {(g["away_id"], g["home_id"]): g for g in schedule}

    alerted = _load_alerted()
    alerts_sent = 0

    for row in rows:
        game_id = row["game_id"]
        alert_key = f"lineup_{game_id}"
        if alert_key in alerted:
            continue

        try:
            game_dt = datetime.fromisoformat(
                row["game_time"].replace("Z", "+00:00")
            ).astimezone(ET)
            mins_until = (game_dt - now_et).total_seconds() / 60
        except Exception:
            continue

        if not (30 <= mins_until <= 90):
            continue

        mlb_game = mlb_by_teams.get((row["away_team_id"], row["home_team_id"]))
        if not mlb_game:
            continue

        home_prob = (mlb_game.get("home_probable_pitcher") or "").strip()
        away_prob = (mlb_game.get("away_probable_pitcher") or "").strip()

        expected_home = _player_name(conn, row["home_starter_id"])
        expected_away = _player_name(conn, row["away_starter_id"])

        msgs = []
        pitch_et = game_dt.strftime("%-I:%M %p ET")

        if expected_away and not away_prob:
            msgs.append(f"⚠️ <b>{row['away']}</b> starter TBD ({int(mins_until)} min to pitch)")
        elif expected_away and away_prob and not _name_matches(expected_away, away_prob):
            msgs.append(
                f"🔄 <b>{row['away']}</b> starter changed\n"
                f"   Model: {expected_away} → Now: {away_prob}"
            )

        if expected_home and not home_prob:
            msgs.append(f"⚠️ <b>{row['home']}</b> starter TBD ({int(mins_until)} min to pitch)")
        elif expected_home and home_prob and not _name_matches(expected_home, home_prob):
            msgs.append(
                f"🔄 <b>{row['home']}</b> starter changed\n"
                f"   Model: {expected_home} → Now: {home_prob}"
            )

        alerted.add(alert_key)

        if msgs:
            text = (
                f"🚨 <b>LINEUP ALERT — {row['away']} @ {row['home']}</b>  🕐 {pitch_et}\n\n"
                + "\n".join(msgs)
                + "\n\n<i>Pick was built on different starter data — review before betting.</i>"
            )
            send_private_alert(text)
            print(f"[alerts] Alert sent: {row['away']} @ {row['home']}")
            alerts_sent += 1
        else:
            print(f"[alerts] {row['away']} @ {row['home']} — starters confirmed, no change")

    conn.close()
    _save_alerted(alerted)
    print(f"[alerts] Done. {alerts_sent} alert(s) sent.")


if __name__ == "__main__":
    run_alerts()
