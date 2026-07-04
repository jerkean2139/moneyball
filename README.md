# Moneyball

Sports betting analytics platform: model-driven daily picks for MLB and NBA, horse racing cards, Kelly-criterion staking, backtesting, closing-line-value tracking, and Telegram alerting — with a PIN-gated FastAPI dashboard.

Extracted from `kob-command-center-v2` (July 2026) as a standalone repo. It has no dependencies on the rest of that system.

## What's inside

| Area | Where | What it does |
|---|---|---|
| MLB pipeline | `run_daily.py`, `run_settle.py`, `run_props.py`, `run_alerts.py` | Build the daily card, settle results, player props, live-edge alerts |
| NBA pipeline | `run_nba_daily.py`, `run_nba_settle.py`, `nba/` | NBA spreads/totals/moneylines picks and settlement |
| Horses | `horses.py`, `horse_card.py`, `horse_card_examples/` | Race-card analysis and card generation |
| Model | `model/` | Feature engineering, scoring, calibration, edge finding |
| Strategy | `strategy/` | Kelly staking, bankroll management, risk limits, F5 bets, alt lines |
| Data clients | `data/` | MLB Stats API, The Odds API, Statcast, weather, umpires, lineups, bullpen, platoon splits, travel/rest |
| Dashboard | `api.py`, `static/` | FastAPI server + single-page PWA dashboard |
| Alerts | `notifications.py` | Telegram (primary), Twilio SMS fallback |
| Card chat | `chat.py`, `chat_math.py` | Ask questions about today's card via a local Ollama model |
| Backtesting | `backtest.py` | Historical strategy evaluation |
| Performance | `run_performance_review.py`, `data/clv_tracker.py` | Win/ROI review, closing-line-value tracking |

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # fill in ODDS_API_KEY, PINs, Telegram creds

python init_db.py      # create moneyball.db (MLB); nba/db_init.py for NBA tables
python run_daily.py    # build today's card
python api.py          # dashboard at http://127.0.0.1:3350
```

Runs in `paper` mode by default (`MONEYBALL_MODE=paper`). All configuration is via environment variables — see `.env.example` for the full list. Without `ODDS_API_KEY` the odds client falls back to synthetic odds, which is enough to exercise the pipeline.

## Tests

```bash
pip install pytest pytest-cov
pytest tests/unit --cov=strategy --cov=model -m "not integration and not slow"
```

The unit suite (13 files covering staking math, scoring, risk, edge finding, settlement, horses, and card chat) uses temp SQLite databases and monkeypatching — no live services required.

## Scheduling

The pipelines are designed for cron. Typical layout (ET):

```cron
30 10 * * *  python run_daily.py              # morning card
0  11 * * *  python run_props.py              # props card
*/15 17-23 * * *  python run_alerts.py        # live-edge scans during games
30 2  * * *  python run_settle.py             # settle yesterday
0  3  * * 1  python run_performance_review.py # weekly review
```

## Notes

- `moneyball.db` (SQLite) is created at the repo root at runtime and is gitignored. If you're migrating from kob-command-center-v2, copy your existing `moneyball/moneyball.db` here to keep pick history and bankroll state.
- Caches are written to `/tmp/moneyball_*` and are safe to delete.
- Card images (`card_image.py`) prefer DejaVu fonts (`/usr/share/fonts/truetype/dejavu/`); PIL's default font is used if absent.
- Dashboard auth requires `MONEYBALL_APP_PIN` to be set; with no PINs configured, all logins are rejected.
