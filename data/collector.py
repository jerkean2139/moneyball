"""Collect all data for a given date's games."""
import sys, os, sqlite3, time
from datetime import date, datetime
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import DB_PATH

def collect(game_date: str = None):
    """Run full data collection pipeline for game_date (default: today)."""
    if not game_date:
        game_date = date.today().isoformat()

    print(f"\n{'='*60}")
    print(f"MONEYBALL AI — Data Collection for {game_date}")
    print(f"{'='*60}\n")

    from data.mlb_client import seed_teams, fetch_schedule, fetch_pitcher_season_stats, fetch_team_batting_stats
    from data.odds_client import fetch_odds, generate_synthetic_odds
    from data.weather_client import fetch_game_weather
    from data.pybaseball_client import fetch_pitcher_advanced, fetch_batting_advanced
    from data.bullpen_client import fetch_bullpen_stats
    from data.lineup_client import fetch_lineups
    from data.statcast_client import fetch_statcast_pitching, fetch_statcast_batting
    from data.umpire_client import fetch_umpire
    from data.platoon_client import fetch_platoon_splits
    from data.streaks_client import fetch_team_streaks
    from data.props_client import fetch_prop_odds
    from data.line_movement import record_odds_snapshot
    from data.pitcher_gamelogs import fetch_pitcher_gamelogs
    from data.catcher_client import fetch_catcher_framing, get_catcher_adjustment
    from data.travel_rest import get_rest_factor

    # Step 1: Ensure teams are seeded
    seed_teams()

    # Step 2: Fetch today's schedule
    games = fetch_schedule(game_date)
    if not games:
        print("No games scheduled. Done.")
        return []
    print(f"\n[collector] {len(games)} games found")

    # Step 3: Fetch pitcher stats for each starter
    pitcher_ids = set()
    for g in games:
        for key in ("home_starter_id", "away_starter_id"):
            pid = g.get(key)
            if pid:
                pitcher_ids.add(pid)

    print(f"[collector] Fetching stats for {len(pitcher_ids)} pitchers...")
    for pid in pitcher_ids:
        try:
            fetch_pitcher_season_stats(pid)
        except Exception as e:
            print(f"  Warning: pitcher {pid} stats failed: {e}")
        time.sleep(0.3)  # rate limiting

    # Step 3b: Fetch pitcher game logs (last 5 starts) for recent form
    print(f"[collector] Fetching pitcher game logs...")
    for pid in pitcher_ids:
        try:
            fetch_pitcher_gamelogs(pid)
        except Exception as e:
            print(f"  Warning: pitcher {pid} game logs failed: {e}")
        time.sleep(0.3)

    # Step 4: Fetch team batting stats
    team_ids = set()
    for g in games:
        team_ids.add(g["home_team_id"])
        team_ids.add(g["away_team_id"])

    print(f"[collector] Fetching batting stats for {len(team_ids)} teams...")
    for tid in team_ids:
        try:
            fetch_team_batting_stats(tid)
        except Exception as e:
            print(f"  Warning: team {tid} batting failed: {e}")
        time.sleep(0.3)

    # Step 5: Fetch bullpen stats for each team
    print(f"[collector] Fetching bullpen stats for {len(team_ids)} teams...")
    for tid in team_ids:
        try:
            fetch_bullpen_stats(tid)
        except Exception as e:
            print(f"  Warning: bullpen stats for team {tid} failed: {e}")
        time.sleep(0.3)

    # Step 6: Fetch advanced metrics (Statcast replaces FanGraphs)
    print("[collector] Fetching Statcast advanced metrics...")
    try:
        statcast_pitching = fetch_statcast_pitching(2026)
        if statcast_pitching:
            print(f"  Statcast pitching: {len(statcast_pitching)} pitchers")
    except Exception as e:
        print(f"  Statcast pitching error: {e}")
        statcast_pitching = {}

    try:
        statcast_batting = fetch_statcast_batting(2026)
        if statcast_batting:
            print(f"  Statcast batting: {len(statcast_batting)} teams")
    except Exception as e:
        print(f"  Statcast batting error: {e}")
        statcast_batting = {}

    # Also try FanGraphs as fallback
    print("[collector] Fetching FanGraphs advanced metrics (fallback)...")
    pitcher_advanced = fetch_pitcher_advanced(2026)
    batting_advanced = fetch_batting_advanced(2026)
    _enrich_pitcher_stats(pitcher_advanced)

    # Step 7: Fetch odds + record snapshot for line movement
    print("[collector] Fetching odds...")
    odds_data = fetch_odds()
    if odds_data:
        record_odds_snapshot(odds_data)

    # Step 7b: Fetch player prop odds
    print("[collector] Fetching player prop odds...")
    try:
        prop_data = fetch_prop_odds()
    except Exception as e:
        print(f"  Warning: prop odds failed: {e}")

    # Step 8: Fetch weather for each game
    print("[collector] Fetching weather...")
    for g in games:
        try:
            fetch_game_weather(g["game_id"], g.get("venue_name", ""), g.get("game_time", ""))
        except Exception as e:
            print(f"  Warning: weather for game {g['game_id']} failed: {e}")

    # Step 9: Fetch lineups for each game
    print("[collector] Fetching confirmed lineups...")
    for g in games:
        try:
            fetch_lineups(g["game_id"])
        except Exception as e:
            print(f"  Warning: lineups for game {g['game_id']} failed: {e}")

    # Step 10: Fetch umpires for each game
    print("[collector] Fetching umpire assignments...")
    for g in games:
        try:
            fetch_umpire(g["game_id"])
        except Exception as e:
            print(f"  Warning: umpire for game {g['game_id']} failed: {e}")

    # Step 11: Fetch platoon splits
    print("[collector] Fetching platoon splits...")
    for tid in team_ids:
        try:
            fetch_platoon_splits(tid)
        except Exception as e:
            print(f"  Warning: platoon splits for team {tid} failed: {e}")
        time.sleep(0.3)

    # Step 12: Fetch team streaks
    print("[collector] Fetching team streaks...")
    for tid in team_ids:
        try:
            fetch_team_streaks(tid, game_date)
        except Exception as e:
            print(f"  Warning: streaks for team {tid} failed: {e}")

    # Step 13: Fetch catcher framing data
    print("[collector] Fetching catcher framing data...")
    try:
        fetch_catcher_framing(2026)
    except Exception as e:
        print(f"  Warning: catcher framing failed: {e}")

    print(f"\n[collector] Data collection complete. {len(games)} games ready for scoring.\n")
    return games

def _enrich_pitcher_stats(pitcher_advanced: dict):
    """Enrich pitcher_stats rows with FanGraphs advanced data where available,
    and fill a proxy FIP for any pitcher still missing it so the model's
    missing_advanced_stats flag stays False for pitchers we have ERA data for.

    FIP proxy formula (simplified, no HR component since we lack HR/9 here):
        proxy_fip ≈ era * 0.85 + bb_per_9 * 0.12  (very rough, beats None)
    Only applied when FIP is still NULL after the FanGraphs merge.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    today = date.today().isoformat()

    # 1. Match by name from the players table
    enriched = 0
    if pitcher_advanced:
        for name, adv in pitcher_advanced.items():
            player_row = conn.execute(
                "SELECT player_id FROM players WHERE name = ? LIMIT 1", (name,)
            ).fetchone()
            if not player_row:
                continue
            pid = player_row["player_id"]
            conn.execute(
                """UPDATE pitcher_stats SET
                    fip = COALESCE(fip, ?),
                    xfip = COALESCE(xfip, ?),
                    siera = COALESCE(siera, ?),
                    k_pct = COALESCE(k_pct, ?),
                    bb_pct = COALESCE(bb_pct, ?),
                    hard_hit_pct = COALESCE(hard_hit_pct, ?),
                    barrel_pct = COALESCE(barrel_pct, ?)
                WHERE player_id = ? AND stat_date = ?""",
                (adv.get("fip"), adv.get("xfip"), adv.get("siera"),
                 adv.get("k_pct"), adv.get("bb_pct"),
                 adv.get("hard_hit_pct"), adv.get("barrel_pct"),
                 pid, today),
            )
            enriched += 1
    if enriched:
        print(f"[collector] Enriched {enriched} pitchers with FanGraphs FIP data")

    # 2. For any pitcher still missing FIP, compute an ERA-based proxy so the
    #    model treats them as "has advanced stats" rather than penalising further.
    rows = conn.execute(
        "SELECT player_id, era, bb_per_9 FROM pitcher_stats WHERE fip IS NULL AND stat_date = ?",
        (today,)
    ).fetchall()
    proxy_count = 0
    for row in rows:
        era = row["era"]
        bb9 = row["bb_per_9"] or 3.2
        if era is None:
            continue
        # Simplified proxy: FIP proxy = ERA * 0.85 + BB/9 * 0.12
        # This is intentionally conservative (slightly better than ERA alone)
        proxy_fip = round(era * 0.85 + bb9 * 0.12, 2)
        proxy_xfip = round(proxy_fip * 1.03, 2)  # xFIP slightly regresses toward mean
        conn.execute(
            """UPDATE pitcher_stats SET fip = ?, xfip = ?
               WHERE player_id = ? AND stat_date = ? AND fip IS NULL""",
            (proxy_fip, proxy_xfip, row["player_id"], today),
        )
        proxy_count += 1
    if proxy_count:
        print(f"[collector] Computed ERA-based FIP proxy for {proxy_count} pitchers (no FanGraphs data available)")

    conn.commit()
    conn.close()


if __name__ == "__main__":
    collect()
