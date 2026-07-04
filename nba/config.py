"""NBA Moneyball — Constants & Configuration"""
import os

SEASON = "2025-26"
HOME_COURT_PTS   = 3.0    # NBA home court advantage in points
MIN_CONFIDENCE   = 55     # minimum confidence to generate a pick
MIN_EDGE_PCT     = 0.04   # 4% edge minimum for NBA (tighter market than MLB)
MIN_SPREAD_DIFF  = 1.5    # model must differ from book by >= 1.5 pts to bet spread
MIN_TOTAL_DIFF   = 3.0    # model must differ from book total by >= 3 pts
SPREAD_TO_WINPROB = 0.17  # logistic scale: 1 pt ≈ ~4% win prob change

NBA_MODEL_VERSION = "v1.0-nba"

# Bet type labels
SPREAD_BET  = "nba_spread"
TOTAL_BET   = "nba_total"
ML_BET      = "nba_ml"
PROP_BET    = "nba_prop"

# Risk
MAX_DAILY_NBA_PICKS = 8

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "moneyball.db")
