#!/usr/bin/env python3
"""Moneyball AI — FastAPI Server"""
import json, os, sqlite3
from datetime import date, datetime
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import sys
sys.path.insert(0, os.path.dirname(__file__))
from config import DB_PATH, API_PORT, API_HOST, MODE, INITIAL_BANKROLL
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

APP_PIN   = os.environ.get("MONEYBALL_APP_PIN", "")
GUEST_PIN = os.environ.get("MONEYBALL_GUEST_PIN", "")

app = FastAPI(title="Moneyball AI", version="1.0")
_cors_origins = [o.strip() for o in os.environ.get("CORS_ALLOWED_ORIGINS", "").split(",") if o.strip()]
if _cors_origins:
    app.add_middleware(CORSMiddleware, allow_origins=_cors_origins, allow_methods=["*"], allow_headers=["*"], allow_credentials=True)

def _db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

@app.get("/health")
def health():
    return {"status": "ok", "service": "moneyball", "mode": MODE}

@app.get("/moneyball/card/today")
def card_today():
    """Get today's betting card."""
    return _get_card(date.today().isoformat())

@app.get("/moneyball/card/{card_date}")
def card_by_date(card_date: str):
    """Get card for a specific date."""
    return _get_card(card_date)

def _get_card(card_date: str):
    conn = _db()
    row = conn.execute("SELECT card_json FROM daily_cards WHERE card_date = ?", (card_date,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(404, f"No card for {card_date}")
    return json.loads(row["card_json"])

@app.get("/moneyball/bankroll")
def bankroll():
    """Get bankroll history."""
    conn = _db()
    rows = conn.execute("SELECT * FROM bankroll ORDER BY date DESC LIMIT 60").fetchall()
    conn.close()
    if not rows:
        return {"current": INITIAL_BANKROLL, "history": []}
    return {
        "current": rows[0]["ending_balance"] or rows[0]["starting_balance"],
        "history": [dict(r) for r in rows],
    }

@app.get("/moneyball/performance")
def performance():
    """Get overall performance stats."""
    conn = _db()
    total = conn.execute("SELECT count(*) as n FROM picks WHERE result != 'pending'").fetchone()["n"]
    wins = conn.execute("SELECT count(*) as n FROM picks WHERE result = 'won'").fetchone()["n"]
    losses = conn.execute("SELECT count(*) as n FROM picks WHERE result = 'lost'").fetchone()["n"]
    pushes = conn.execute("SELECT count(*) as n FROM picks WHERE result = 'push'").fetchone()["n"]
    pending = conn.execute("SELECT count(*) as n FROM picks WHERE result = 'pending'").fetchone()["n"]

    # By bet type
    by_type = conn.execute("""
        SELECT bet_type,
               count(*) as total,
               sum(case when result='won' then 1 else 0 end) as wins,
               sum(case when result='lost' then 1 else 0 end) as losses,
               sum(actual_payout) as total_payout,
               sum(stake) as total_staked
        FROM picks WHERE result != 'pending'
        GROUP BY bet_type
    """).fetchall()

    # Total P&L
    total_payout = conn.execute("SELECT sum(actual_payout) as s FROM picks WHERE result = 'won'").fetchone()["s"] or 0
    total_staked = conn.execute("SELECT sum(stake) as s FROM picks WHERE result != 'pending'").fetchone()["s"] or 0

    conn.close()

    win_rate = (wins / total * 100) if total > 0 else 0
    roi = ((total_payout - total_staked) / total_staked * 100) if total_staked > 0 else 0

    return {
        "total_settled": total,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "pending": pending,
        "win_rate": round(win_rate, 1),
        "roi": round(roi, 1),
        "total_profit": round(total_payout - total_staked, 2),
        "by_type": [dict(r) for r in by_type],
    }

@app.get("/moneyball/picks")
def picks(game_date: str = None, result: str = None, limit: int = 50):
    """Get picks with optional filters."""
    conn = _db()
    query = "SELECT * FROM picks WHERE 1=1"
    params = []
    if game_date:
        query += " AND game_date = ?"
        params.append(game_date)
    if result:
        query += " AND result = ?"
        params.append(result)
    query += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(query, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]

@app.get("/moneyball/games/today")
def games_today():
    """Get today's games with predictions."""
    today = date.today().isoformat()
    conn = _db()
    games = conn.execute("""
        SELECT g.*, p.home_win_prob, p.away_win_prob, p.predicted_total, p.confidence,
               ht.abbreviation as home_abbr, at.abbreviation as away_abbr
        FROM games g
        LEFT JOIN predictions p ON g.game_id = p.game_id AND p.game_date = ?
        LEFT JOIN teams ht ON g.home_team_id = ht.team_id
        LEFT JOIN teams at ON g.away_team_id = at.team_id
        WHERE g.game_date = ?
        ORDER BY g.game_time
    """, (today, today)).fetchall()
    conn.close()
    return [dict(g) for g in games]

@app.get("/moneyball/pnl")
def pnl():
    """Get P&L tracking data: daily results, cumulative profit, CLV."""
    conn = _db()

    # Daily P&L from bankroll table
    daily = conn.execute("""
        SELECT date, starting_balance, ending_balance, total_staked,
               total_won, total_lost, num_picks, num_wins, num_losses, num_pushes, roi_pct
        FROM bankroll ORDER BY date
    """).fetchall()

    # Settled picks with results
    settled = conn.execute("""
        SELECT game_date, bet_type, side, odds, stake, result, actual_payout,
               edge_pct, confidence, reasoning
        FROM picks WHERE result != 'pending'
        ORDER BY game_date DESC, created_at DESC
        LIMIT 200
    """).fetchall()

    # Summary by bet type
    by_type = conn.execute("""
        SELECT bet_type,
               COUNT(*) as total,
               SUM(CASE WHEN result='won' THEN 1 ELSE 0 END) as wins,
               SUM(CASE WHEN result='lost' THEN 1 ELSE 0 END) as losses,
               SUM(CASE WHEN result='push' THEN 1 ELSE 0 END) as pushes,
               SUM(stake) as total_staked,
               SUM(CASE WHEN result='won' THEN actual_payout ELSE 0 END) as total_payout,
               AVG(edge_pct) as avg_edge,
               AVG(confidence) as avg_confidence
        FROM picks WHERE result != 'pending'
        GROUP BY bet_type
    """).fetchall()

    # Summary by confidence tier
    by_tier = conn.execute("""
        SELECT
            CASE
                WHEN confidence BETWEEN 55 AND 64 THEN '55-64'
                WHEN confidence BETWEEN 65 AND 74 THEN '65-74'
                WHEN confidence BETWEEN 75 AND 84 THEN '75-84'
                WHEN confidence BETWEEN 85 AND 94 THEN '85-94'
                WHEN confidence BETWEEN 95 AND 100 THEN '95-100'
                ELSE 'other'
            END as tier,
            COUNT(*) as total,
            SUM(CASE WHEN result='won' THEN 1 ELSE 0 END) as wins,
            SUM(stake) as total_staked,
            SUM(CASE WHEN result='won' THEN actual_payout ELSE 0 END) as total_payout
        FROM picks WHERE result != 'pending'
        GROUP BY tier
    """).fetchall()

    # Cumulative P&L series for chart
    cumulative = []
    running = 0.0
    for row in conn.execute("""
        SELECT game_date, result, stake, actual_payout
        FROM picks WHERE result != 'pending'
        ORDER BY game_date, created_at
    """).fetchall():
        if row["result"] == "won":
            running += row["actual_payout"] - row["stake"]
        elif row["result"] == "lost":
            running -= row["stake"]
        cumulative.append({"date": row["game_date"], "cumulative_pnl": round(running, 2)})

    conn.close()

    return {
        "daily": [dict(r) for r in daily],
        "settled_picks": [dict(r) for r in settled],
        "by_type": [dict(r) for r in by_type],
        "by_tier": [dict(r) for r in by_tier],
        "cumulative": cumulative,
    }

@app.get("/moneyball/accuracy")
def accuracy():
    """Confidence calibration — how accurate is each confidence band?"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """SELECT confidence, result
           FROM picks
           WHERE result IN ('won','lost') AND confidence IS NOT NULL
           ORDER BY confidence"""
    ).fetchall()
    conn.close()

    # Bin into confidence bands: 55-59, 60-64, 65-69, 70-74, 75+
    bands = {}
    for r in rows:
        c = int(r["confidence"])
        band = f"{(c // 5) * 5}-{(c // 5) * 5 + 4}%"
        if band not in bands:
            bands[band] = {"band": band, "min_conf": (c // 5) * 5, "wins": 0, "losses": 0}
        if r["result"] == "won":
            bands[band]["wins"] += 1
        else:
            bands[band]["losses"] += 1

    calibration = []
    for band_data in sorted(bands.values(), key=lambda x: x["min_conf"]):
        total = band_data["wins"] + band_data["losses"]
        win_rate = round(band_data["wins"] / total * 100, 1) if total else 0
        mid_conf = band_data["min_conf"] + 2.5
        calibration.append({
            "band": band_data["band"],
            "mid_conf": mid_conf,
            "wins": band_data["wins"],
            "losses": band_data["losses"],
            "total": total,
            "win_rate": win_rate,
            "edge": round(win_rate - mid_conf, 1),  # positive = model underpromised
        })

    total_settled = len(rows)
    overall_win_rate = round(sum(1 for r in rows if r["result"] == "won") / total_settled * 100, 1) if total_settled else 0

    # Closed-loop calibration state — surfaces whether temperature scaling is active.
    try:
        from model.calibration import current_state as _cal_state
        cal = _cal_state()
    except Exception:
        cal = {"temperature": 1.0, "n_samples": 0, "log_loss": None}

    return {
        "calibration": calibration,
        "total_settled": total_settled,
        "overall_win_rate": overall_win_rate,
        "well_calibrated": all(abs(c["edge"]) < 10 for c in calibration if c["total"] >= 3),
        "temperature_scaling": cal,
    }


@app.get("/moneyball/settings")
def settings():
    return {"mode": MODE, "bankroll": INITIAL_BANKROLL, "db_path": DB_PATH}


# ── NBA Endpoints ──────────────────────────────────────────────────────────────

@app.get("/nba/today")
def nba_today():
    today = date.today().isoformat()
    try:
        from nba.db_init import init_nba_tables
        init_nba_tables()
    except Exception:
        pass
    conn  = _db()

    # Today's NBA games
    games = conn.execute(
        """SELECT g.game_id, g.game_date, g.game_time, g.status,
                  g.home_score, g.away_score, g.series_game,
                  ht.abbreviation as home_abbr, at.abbreviation as away_abbr,
                  ht.name as home_name, at.name as away_name,
                  p.predicted_spread, p.predicted_total,
                  p.home_win_prob, p.confidence
           FROM nba_games g
           LEFT JOIN nba_teams ht ON ht.team_id = g.home_team_id
           LEFT JOIN nba_teams at ON at.team_id = g.away_team_id
           LEFT JOIN nba_predictions p ON p.game_id = g.game_id
           WHERE g.game_date = ?
           ORDER BY g.game_time""",
        (today,),
    ).fetchall()

    # Today's NBA picks (with game label)
    picks = conn.execute(
        """SELECT p.*, at.abbreviation||' @ '||ht.abbreviation as game,
                  g.game_time
           FROM picks p
           LEFT JOIN nba_games g ON g.game_id = printf('%010d', p.game_id)
           LEFT JOIN nba_teams ht ON ht.team_id = g.home_team_id
           LEFT JOIN nba_teams at ON at.team_id = g.away_team_id
           WHERE p.game_date = ? AND p.sport = 'nba'
           ORDER BY g.game_time, p.created_at""",
        (today,),
    ).fetchall()

    # Recent NBA results
    recent = conn.execute(
        """SELECT game_date, bet_type, side, odds, result, stake,
                  actual_payout, confidence, edge_pct
           FROM picks
           WHERE sport = 'nba' AND result != 'pending'
           ORDER BY game_date DESC, created_at DESC LIMIT 50""",
    ).fetchall()

    conn.close()
    return {
        "date":          today,
        "games":         [dict(g) for g in games],
        "picks":         [dict(p) for p in picks],
        "recent_results": [dict(r) for r in recent],
    }


@app.get("/nba/performance")
def nba_performance():
    conn = _db()
    by_type = conn.execute("""
        SELECT bet_type,
               SUM(CASE WHEN result='won' THEN 1 ELSE 0 END) as wins,
               SUM(CASE WHEN result='lost' THEN 1 ELSE 0 END) as losses,
               SUM(CASE WHEN result='push' THEN 1 ELSE 0 END) as pushes,
               SUM(stake) as total_staked,
               SUM(CASE WHEN result='won' THEN actual_payout ELSE 0 END) as total_payout
        FROM picks WHERE sport='nba' AND result != 'pending'
        GROUP BY bet_type
    """).fetchall()
    conn.close()
    total_staked = sum(r["total_staked"] or 0 for r in by_type)
    total_payout = sum(r["total_payout"] or 0 for r in by_type)
    wins   = sum(r["wins"] or 0 for r in by_type)
    losses = sum(r["losses"] or 0 for r in by_type)
    return {
        "wins": wins, "losses": losses,
        "win_rate": round(wins / max(wins + losses, 1) * 100, 1),
        "net_pnl":  round(total_payout - total_staked, 2),
        "roi":      round((total_payout - total_staked) / max(total_staked, 1) * 100, 1),
        "by_type":  [dict(r) for r in by_type],
    }


@app.post("/moneyball/auth")
async def auth(request: Request):
    body = await request.json()
    pin = body.get("pin", "")
    # PINs are required: set MONEYBALL_APP_PIN (owner) and optionally
    # MONEYBALL_GUEST_PIN (read-only) in the environment. With no PINs
    # configured, all auth attempts are rejected.
    if APP_PIN and pin == APP_PIN:
        return {"ok": True, "is_owner": True}
    if GUEST_PIN and pin == GUEST_PIN:
        return {"ok": True, "is_owner": False}
    raise HTTPException(401, "invalid PIN")


@app.post("/moneyball/chat")
async def chat_endpoint(request: Request):
    body = await request.json()
    message  = body.get("message", "").strip()
    chat_id  = body.get("chat_id", "pwa")
    is_owner = bool(body.get("is_owner", False))
    if not message:
        raise HTTPException(400, "message required")
    try:
        from chat import ask
        reply = ask(str(chat_id), message, is_owner=is_owner)
        return {"reply": reply}
    except Exception as exc:
        raise HTTPException(500, str(exc))


@app.get("/moneyball/today")
def today_full():
    """Single call for the PWA — card + pending picks + recent results."""
    today = date.today().isoformat()
    conn  = _db()

    card_row = conn.execute(
        "SELECT card_json FROM daily_cards WHERE card_date = ?", (today,)
    ).fetchone()
    card = json.loads(card_row["card_json"]) if card_row else None

    pending = conn.execute(
        "SELECT * FROM picks WHERE game_date = ? ORDER BY created_at", (today,)
    ).fetchall()

    recent = conn.execute("""
        SELECT game_date, bet_type, side, odds, result, stake,
               actual_payout, confidence, edge_pct, reasoning
        FROM picks
        WHERE game_date >= date('now', '-14 days') AND result != 'pending'
        ORDER BY game_date DESC, created_at DESC LIMIT 100
    """).fetchall()

    bankroll_row = conn.execute(
        "SELECT ending_balance, mode, date FROM bankroll ORDER BY date DESC LIMIT 1"
    ).fetchone()

    conn.close()
    return {
        "date": today,
        "card": card,
        "pending_picks": [dict(p) for p in pending],
        "recent_results": [dict(r) for r in recent],
        "bankroll": dict(bankroll_row) if bankroll_row else {"ending_balance": 300.0, "mode": "paper"},
    }


# Serve the SPA
@app.get("/moneyball/app")
def serve_app():
    html_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    if os.path.exists(html_path):
        return FileResponse(html_path, media_type="text/html")
    return HTMLResponse("<h1>Moneyball AI</h1><p>Frontend not built yet.</p>")

# Mount static files
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/moneyball/static", StaticFiles(directory=static_dir), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=API_PORT)
