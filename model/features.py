import sys, os, math, sqlite3
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import DB_PATH

# League averages (2025 MLB, will update as 2026 data accumulates)
LEAGUE_AVG = {
    "era": 4.10, "fip": 4.05, "xfip": 4.00, "whip": 1.28,
    "xera": 4.10, "xwoba": 0.315,
    "k_per_9": 8.5, "bb_per_9": 3.2, "k_pct": 0.225, "bb_pct": 0.085,
    "hard_hit_pct": 0.38, "barrel_pct": 0.07,
    "ops": 0.710, "wrc_plus": 100, "iso": 0.150, "babip": 0.295,
    "runs_per_game": 4.3, "bullpen_era": 4.00, "bullpen_fip": 4.00,
}

def z_score(value, league_avg, lower_is_better=False):
    """Compute a simple z-score. Returns 0 if value is None.
    For stats where lower is better (ERA, WHIP), invert the sign.
    Approximate std dev as 25% of league average.
    """
    if value is None:
        return 0.0
    std = league_avg * 0.25 if league_avg != 0 else 1.0
    z = (value - league_avg) / std
    return -z if lower_is_better else z


def regress_to_mean(value, league_avg, games_started):
    """Bayesian shrinkage toward league mean based on sample size.
    With few starts, weight heavily toward the mean.
    blend = GS / (GS + 10): at 2 GS → 17% own data, at 10 GS → 50%, at 30 GS → 75%.
    """
    if value is None:
        return None
    blend = games_started / (games_started + 10)
    return value * blend + league_avg * (1 - blend)

def build_pitcher_composite(stats: dict) -> float:
    """Build a composite pitcher quality score from individual stats.

    Higher = better pitcher. Stats are regressed toward league mean based on
    games_started to handle small early-season samples.

    Statcast-aware: when xERA and xwOBA-against are available (populated by
    statcast_client), they take priority because they remove batted-ball luck
    that contaminates ERA/FIP. Falls back to the FIP/xFIP/K%/HardHit/BB%
    composite otherwise.

    Weighting (when xERA + xwOBA available):
        xERA 25%, xwOBA 20%, FIP 20%, xFIP 15%, K% 10%, HardHit (inv) 10%
    Weighting (fallback):
        FIP 30%, xFIP 25%, K% 20%, HardHit (inv) 15%, BB% (inv) 10%
    """
    gs = max(1, stats.get("games_started") or 1)

    fip = regress_to_mean(stats.get("fip"), LEAGUE_AVG["fip"], gs)
    xfip = regress_to_mean(stats.get("xfip"), LEAGUE_AVG["xfip"], gs)
    xera = regress_to_mean(stats.get("xera"), LEAGUE_AVG["xera"], gs)
    xwoba = regress_to_mean(stats.get("xwoba"), LEAGUE_AVG["xwoba"], gs)
    k_raw = stats.get("k_pct") or stats.get("k_per_9")
    k_avg = LEAGUE_AVG["k_pct"] if stats.get("k_pct") else LEAGUE_AVG["k_per_9"]
    k_reg = regress_to_mean(k_raw, k_avg, gs)
    hh = regress_to_mean(stats.get("hard_hit_pct"), LEAGUE_AVG["hard_hit_pct"], gs)
    bb_raw = stats.get("bb_pct") or stats.get("bb_per_9")
    bb_avg = LEAGUE_AVG["bb_pct"] if stats.get("bb_pct") else LEAGUE_AVG["bb_per_9"]
    bb_reg = regress_to_mean(bb_raw, bb_avg, gs)

    fip_z   = z_score(fip,    LEAGUE_AVG["fip"],          lower_is_better=True)
    xfip_z  = z_score(xfip,   LEAGUE_AVG["xfip"],         lower_is_better=True)
    xera_z  = z_score(xera,   LEAGUE_AVG["xera"],         lower_is_better=True)
    xwoba_z = z_score(xwoba,  LEAGUE_AVG["xwoba"],        lower_is_better=True)
    k_z     = z_score(k_reg,  k_avg)
    hh_z    = z_score(hh,     LEAGUE_AVG["hard_hit_pct"], lower_is_better=True)
    bb_z    = z_score(bb_reg, bb_avg,                     lower_is_better=True)

    if stats.get("xera") is not None and stats.get("xwoba") is not None:
        return (0.25 * xera_z + 0.20 * xwoba_z + 0.20 * fip_z +
                0.15 * xfip_z + 0.10 * k_z + 0.10 * hh_z)
    return 0.30 * fip_z + 0.25 * xfip_z + 0.20 * k_z + 0.15 * hh_z + 0.10 * bb_z

def build_feature_vector(game: dict, home_pitcher: dict, away_pitcher: dict,
                          home_batting: dict, away_batting: dict,
                          home_bullpen: dict, away_bullpen: dict,
                          weather: dict,
                          umpire: dict = None, home_streaks: dict = None,
                          away_streaks: dict = None, home_platoon_adj: float = 0.0,
                          away_platoon_adj: float = 0.0,
                          home_lineup_confirmed: bool = False,
                          away_lineup_confirmed: bool = False,
                          home_framing_adj: float = 0.0,
                          away_framing_adj: float = 0.0,
                          home_fatigue_adj: float = 0.0,
                          away_fatigue_adj: float = 0.0,
                          home_recency_adj: float = 0.0,
                          away_recency_adj: float = 0.0,
                          home_series_pos: int = 1,
                          away_series_pos: int = 1) -> dict:
    """Build the complete feature vector for one game.

    Returns dict with all features needed by the scorer:
    - pitching_composite_delta
    - offense_composite_delta
    - bullpen_composite_delta
    - park_weather_factor
    - home_advantage
    - situational_factor
    - home_rpg, away_rpg (for total prediction)
    - pitcher_suppression_factor
    - games_played (for early season discount)
    - missing_advanced_stats (bool)
    """
    # Pitching
    home_p = build_pitcher_composite(home_pitcher)
    away_p = build_pitcher_composite(away_pitcher)
    pitching_delta = home_p - away_p  # positive = home pitcher is better

    # Recent form adjustment (last 3 starts ERA) — regress toward mean based on starts
    gs_home = max(1, home_pitcher.get("games_started") or 1)
    gs_away = max(1, away_pitcher.get("games_started") or 1)
    home_l3_era = regress_to_mean(home_pitcher.get("last_3_era"), LEAGUE_AVG["era"], gs_home)
    away_l3_era = regress_to_mean(away_pitcher.get("last_3_era"), LEAGUE_AVG["era"], gs_away)
    # Cap form z-scores at [-1.5, 1.5] so recent form can't dominate over season composite
    home_recent = max(-1.5, min(1.5, z_score(home_l3_era, LEAGUE_AVG["era"], lower_is_better=True)))
    away_recent = max(-1.5, min(1.5, z_score(away_l3_era, LEAGUE_AVG["era"], lower_is_better=True)))
    pitching_delta = pitching_delta * 0.7 + (home_recent - away_recent) * 0.3

    # Catcher framing adjustment — good framing buys extra strikes, which
    # is worth ±0.5 RPG for top/bottom framers (vs league average). The
    # adjustment from get_catcher_adjustment() is now in raw runs/game units
    # (vs MLB average, capped ±0.5), so the diff ranges ±1.0. We add it to
    # pitching_delta with coefficient 1.0 — at max spread (elite framer vs
    # poor framer), this contributes ±1.0 to pitching_delta, which after
    # WEIGHTS["pitching"]=0.40 and SIGMOID_SCALE=1.2 shifts win prob by
    # roughly 10 points. Consistent with the published research on framing's
    # effect size. The prior 0.5 coefficient + ±0.2 cap was ~5× too small.
    framing_delta = home_framing_adj - away_framing_adj
    pitching_delta += framing_delta * 1.0

    # Offense
    home_off = z_score(home_batting.get("wrc_plus", home_batting.get("ops", 0) * 100 / 0.71),
                        LEAGUE_AVG["wrc_plus"])
    away_off = z_score(away_batting.get("wrc_plus", away_batting.get("ops", 0) * 100 / 0.71),
                        LEAGUE_AVG["wrc_plus"])

    # Recent form (last 7 days)
    home_recent_off = z_score(home_batting.get("last_7_runs_per_game"), LEAGUE_AVG["runs_per_game"])
    away_recent_off = z_score(away_batting.get("last_7_runs_per_game"), LEAGUE_AVG["runs_per_game"])
    offense_delta = (home_off - away_off) * 0.7 + (home_recent_off - away_recent_off) * 0.3

    # Bullpen
    home_bp = z_score(home_bullpen.get("era"), LEAGUE_AVG["bullpen_era"], lower_is_better=True)
    away_bp = z_score(away_bullpen.get("era"), LEAGUE_AVG["bullpen_era"], lower_is_better=True)
    # Fatigue: heavy recent workload is negative
    home_fatigue = -0.5 if (home_bullpen.get("last_7_innings") or 0) > 25 else 0
    away_fatigue = -0.5 if (away_bullpen.get("last_7_innings") or 0) > 25 else 0
    bullpen_delta = (home_bp + home_fatigue) - (away_bp + away_fatigue)

    # Park + Weather
    park_factor = game.get("park_factor_runs", 1.0)
    park_adj = (park_factor - 1.0) * 5  # Coors (1.10) → +0.50

    wind_factor = 0.0
    if weather.get("dome"):
        wind_factor = 0.0
    elif weather.get("wind_mph", 0) >= 10:
        # Wind direction is now park-orientation-aware (see weather_client.classify_wind).
        # CF tailwinds are the biggest HR amplifier; CF headwinds suppress the most.
        # LF/RF tailwinds and headwinds are smaller (affect pull-side fly balls only).
        # Crosswinds barely move totals — knuckleballs and outfield play, not HRs.
        wd = weather.get("wind_dir", "calm")
        wind_speed_mult = min(weather.get("wind_mph", 0) / 15.0, 1.5)  # 15 mph = 1.0×, cap at 1.5×
        if wd == "out_to_cf":
            wind_factor = 0.7 * wind_speed_mult
        elif wd in ("out_to_lf", "out_to_rf"):
            wind_factor = 0.4 * wind_speed_mult
        elif wd == "in_from_cf":
            wind_factor = -0.7 * wind_speed_mult
        elif wd in ("in_from_lf", "in_from_rf"):
            wind_factor = -0.4 * wind_speed_mult
        # crosswind / calm: 0.0

    temp_factor = 0.0
    temp = weather.get("temp_f", 72)
    if temp > 85:
        temp_factor = 0.3
    elif temp < 50:
        temp_factor = -0.3

    park_weather = park_adj + wind_factor * 0.3 + temp_factor * 0.2

    # Home advantage (baseline ~3%)
    home_adv = 0.15  # Small positive baseline for home team

    # Situational — combines platoon (vs hand), recency form, fatigue, series.
    # Each signal kept SEPARATE so changing one doesn't accidentally cancel
    # another (the prior code overloaded a single platoon_adj variable in
    # run_daily, hiding bugs like equal series fatigue applied to both teams).
    situational = 0.0

    # Streaks / momentum: zeroed out because public studies (Burke, Baumer)
    # find streakiness has near-zero predictive power for next-game outcomes
    # after controlling for opponent quality. Labels stay in scorer.py for
    # display context, but the weight is 0 here. (audit I4)
    STREAK_COEF = 0.0
    if home_streaks and home_streaks.get("streak_adjustment"):
        situational += home_streaks["streak_adjustment"] * STREAK_COEF
    if away_streaks and away_streaks.get("streak_adjustment"):
        situational -= away_streaks["streak_adjustment"] * STREAK_COEF

    # Platoon: how well each offense hits vs opposing pitcher's hand
    situational += (home_platoon_adj - away_platoon_adj) * 0.30

    # Recency: weighted-batting recency delta (hot/cold form by RPG)
    situational += (home_recency_adj - away_recency_adj) * 0.20

    # Fatigue: travel/rest/timezone change. Asymmetric — both teams can be
    # fatigued differently (travel from west coast vs no travel, etc.).
    situational += (home_fatigue_adj - away_fatigue_adj) * 0.30

    # Series position: home team carries more bullpen wear in a series at
    # home (their relievers worked previous nights). Asymmetric: only the
    # team whose ballpark we're in this series gets the penalty. The prior
    # code added the same penalty to both teams' platoon, which made the
    # net effect zero — see audit C6.
    if home_series_pos >= 3:
        situational -= (home_series_pos - 2) * 0.06   # home bullpen tired
    if away_series_pos >= 3:
        # Away team series fatigue is mostly travel — already handled in
        # fatigue_adj. Keep at 0 here to avoid double-counting.
        pass

    # Umpire adjustment (affects totals more than sides)
    ump_adj = 0.0
    if umpire:
        ump_rpg = umpire.get("ump_runs_per_game", 8.8)
        ump_adj = (ump_rpg - 8.8) / 8.8  # positive = hitter-friendly ump

    # Totals prediction inputs
    home_rpg = home_batting.get("runs_per_game", LEAGUE_AVG["runs_per_game"])
    away_rpg = away_batting.get("runs_per_game", LEAGUE_AVG["runs_per_game"])

    # Clamp deltas to [-2, 2] range to prevent extreme outliers
    def clamp(v, lo=-2.0, hi=2.0):
        return max(lo, min(hi, v))

    # Pitcher suppression (good pitchers reduce total, bad pitchers inflate it)
    # Use clamped values to prevent extreme outliers from small samples
    suppression = -(clamp(home_p) + clamp(away_p)) * 0.3

    # Metadata — prefer explicitly provided team games played (from schedule DB),
    # fall back to estimating from pitcher starts as a last resort.
    games_played = game.get("team_games_played") or (
        min(
            home_pitcher.get("games_started", 5),
            away_pitcher.get("games_started", 5)
        ) * 5  # Approximate team games from pitcher starts
    )

    missing_advanced = (home_pitcher.get("fip") is None or away_pitcher.get("fip") is None)
    lineups_confirmed = home_lineup_confirmed and away_lineup_confirmed

    return {
        "pitching_composite_delta": clamp(pitching_delta),
        "offense_composite_delta": clamp(offense_delta),
        "bullpen_composite_delta": clamp(bullpen_delta),
        "park_weather_factor": clamp(park_weather, -1.0, 1.0),
        "home_advantage": home_adv,
        "situational_factor": clamp(situational),
        "home_rpg": home_rpg,
        "away_rpg": away_rpg,
        "pitcher_suppression_factor": suppression,
        "park_factor_runs_adj": park_adj,
        "wind_factor": wind_factor,
        "temp_factor": temp_factor,
        "umpire_adj": ump_adj,
        "games_played": games_played,
        "missing_advanced_stats": missing_advanced,
        "lineups_confirmed": lineups_confirmed,
        "home_pitcher_composite": home_p,
        "away_pitcher_composite": away_p,
        "home_streak_momentum": home_streaks.get("momentum", "neutral") if home_streaks else "neutral",
        "away_streak_momentum": away_streaks.get("momentum", "neutral") if away_streaks else "neutral",
        "framing_delta": framing_delta,
    }
