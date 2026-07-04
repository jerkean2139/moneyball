"""Moneyball AI — Configuration & Constants"""

import os

# ── API Endpoints ──
MLB_STATS_API = "https://statsapi.mlb.com/api/v1"
ODDS_API_BASE = "https://api.the-odds-api.com/v4"

# ── API Keys (from .env) ──
ODDS_API_KEY = os.environ.get("ODDS_API_KEY")

# ── Betting Constants ──
INITIAL_BANKROLL = 300.0
KELLY_FRACTION = 0.20
MAX_DAILY_EXPOSURE_PCT = 0.15  # 15% of bankroll max per day — industry-standard upper bound.
# Prior value of 0.50 was bankroll-threatening on losing slates and not justified
# until the model has demonstrated calibration through closed-loop CLV tracking.
MAX_SINGLE_BET = 25.0
MIN_EDGE_PCT = 0.05
MIN_CONFIDENCE = 55
MAX_PARLAY_LEGS = 6
MAX_PARLAYS_PER_DAY = 2
MAX_PICKS_PER_DAY = 10

# Unit sizing scale: confidence + edge → 1-5 units at $5/unit (fixed until $1000 bankroll)
# Base tier from confidence, +1u bonus if edge clears high-edge threshold
# See strategy/kelly.py:confidence_to_units() for full logic
#   55-64% conf              → 1u ($5)   | +15% edge → 2u ($10)
#   65-74% conf              → 2u ($10)  | +15% edge → 3u ($15)
#   75-84% conf              → 3u ($15)  | +20% edge → 4u ($20)
#   85-94% conf              → 4u ($20)  | +20% edge → 5u ($25)
#   95%+   conf              → 5u ($25)  | max
UNIT_TIERS = {
    (55, 64): 1.0,
    (65, 74): 2.0,
    (75, 84): 3.0,
    (85, 94): 4.0,
    (95, 100): 5.0,
}


def unit_value(bankroll: float) -> float:
    """Dollar value of 1 unit. Fixed $5 increments."""
    return 5.0


# ── Model ──
MODEL_VERSION = "v3.0-full"

# Feature weights (must sum to 1.0)
WEIGHTS = {
    "pitching": 0.40,
    "offense": 0.25,
    "bullpen": 0.15,
    "park_weather": 0.10,
    "home": 0.05,
    "situational": 0.05,
}

SIGMOID_SCALE = 1.2  # Controls how aggressively raw score maps to probability.
# Calibrated for MLB: max raw_score ~1.8 (clamped) maps to ~89% favorite, in line
# with the league's historical favorite ceiling (~70-75% true win rate). The prior
# value of 2.5 produced 95-99% probabilities and systematic overconfidence.

# ── Confidence Discounts ──
EARLY_SEASON_THRESHOLD = 10  # games played before full confidence
EARLY_SEASON_DISCOUNT = 15
MISSING_ADVANCED_DISCOUNT = 10
UNCONFIRMED_LINEUP_DISCOUNT = 0

# ── Mode ──
MODE = os.environ.get("MONEYBALL_MODE", "paper")

# ── Database ──
DB_PATH = os.path.join(os.path.dirname(__file__), "moneyball.db")

# ── Server ──
API_PORT = int(os.environ.get("MONEYBALL_API_PORT", "3350"))
API_HOST = os.environ.get("MONEYBALL_API_HOST", "127.0.0.1")

# ── Dome / Closed-roof Stadiums (no weather impact) ──
# Only includes parks that play **mostly closed**. Retractable roofs that
# typically play OPEN (T-Mobile, Rogers Centre most of the season,
# American Family Field, Minute Maid in non-extreme weather) are NOT here
# — weather still matters at those venues. For perfect accuracy this would
# come from the per-game roof-status field in the MLB feed; until that's
# wired, defaulting to "weather applies" is the safer bias.
#
# Tropicana Field: storm damage (Hurricane Milton, Oct 2024) destroyed the
# fabric roof. Rays played at Steinbrenner Field in 2025. 2026 venue
# depends on repair timeline — keep the dome flag for now since when it's
# in use, it's a fixed dome.
DOME_STADIUMS = {
    "Tropicana Field",
    "Globe Life Field",     # retractable but mostly closed in TX heat
    "Chase Field",          # retractable but mostly closed in AZ heat
    "loanDepot park",       # retractable, mostly closed in FL humidity
}

# ── Ballpark Orientation (compass degrees from home plate to center field) ──
# Sources: ballpark blueprints (mlb.com/ballparks) and Statcast venue metadata.
# Used to convert raw wind direction into "blowing out toward CF / LF / RF" or
# "blowing in from CF / LF / RF" relative to the field — see weather_client.
BALLPARK_ORIENTATION_DEG = {
    "Yankee Stadium":              76,   # E-NE, short porch in RF
    "Fenway Park":                 47,   # NE, Green Monster in LF
    "Oriole Park at Camden Yards": 60,
    "Rogers Centre":               0,    # dome — orientation not relevant
    "Tropicana Field":             45,   # dome (storm-damaged 2025)
    "Guaranteed Rate Field":       45,
    "Progressive Field":           0,    # near-N
    "Comerica Park":               150,  # SE
    "Kauffman Stadium":            45,
    "Target Field":                90,   # E
    "Minute Maid Park":            345,  # retractable
    "Angel Stadium":               45,
    "Oakland Coliseum":            60,   # historical
    "Sutter Health Park":          45,   # A's 2025-2027 home
    "T-Mobile Park":               45,
    "Globe Life Field":            330,  # retractable
    "Chase Field":                 23,   # retractable
    "Coors Field":                 22,   # nearly N — wind effects from S blow out to CF
    "Dodger Stadium":              22,
    "Oracle Park":                 32,   # NE; SE wind off McCovey Cove blows in
    "Petco Park":                  22,
    "Wrigley Field":               40,   # NE; lakefront S/SW wind blows OUT (textbook)
    "Great American Ball Park":    20,
    "loanDepot park":              45,   # retractable
    "American Family Field":       30,   # retractable
    "Citi Field":                  30,
    "Citizens Bank Park":          15,
    "PNC Park":                    115,  # ESE
    "Busch Stadium":               60,
    "Nationals Park":              30,
    "Truist Park":                 145,  # SE
}


# ── Ballpark Coordinates (lat, lon) ──
BALLPARK_COORDS = {
    "Yankee Stadium": (40.8296, -73.9262),
    "Fenway Park": (42.3467, -71.0972),
    "Oriole Park at Camden Yards": (39.2838, -76.6218),
    "Rogers Centre": (43.6414, -79.3894),
    "Tropicana Field": (27.7682, -82.6534),
    "Guaranteed Rate Field": (41.8299, -87.6338),
    "Progressive Field": (41.4962, -81.6852),
    "Comerica Park": (42.3390, -83.0485),
    "Kauffman Stadium": (39.0517, -94.4803),
    "Target Field": (44.9818, -93.2775),
    "Minute Maid Park": (29.7573, -95.3555),
    "Angel Stadium": (33.8003, -117.8827),
    "Oakland Coliseum": (37.7516, -122.2005),
    "T-Mobile Park": (47.5914, -122.3326),
    "Globe Life Field": (32.7473, -97.0845),
    "Chase Field": (33.4455, -112.0667),
    "Coors Field": (39.7559, -104.9942),
    "Dodger Stadium": (34.0739, -118.2400),
    "Oracle Park": (37.7786, -122.3893),
    "Petco Park": (32.7076, -117.1570),
    "Wrigley Field": (41.9484, -87.6553),
    "Great American Ball Park": (39.0974, -84.5065),
    "loanDepot park": (25.7781, -80.2196),
    "American Family Field": (43.0280, -87.9712),
    "Citi Field": (40.7571, -73.8458),
    "Citizens Bank Park": (39.9061, -75.1665),
    "PNC Park": (40.4469, -80.0058),
    "Busch Stadium": (38.6226, -90.1928),
    "Nationals Park": (38.8730, -77.0074),
    "Truist Park": (33.8908, -84.4678),
    "Sutter Health Park": (38.5800, -121.5125),  # A's home 2025-2027
}
