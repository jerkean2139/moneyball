"""Initialize the Moneyball SQLite database."""

import sqlite3
import os
from config import DB_PATH


def init():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript("""
        -- Reference data
        CREATE TABLE IF NOT EXISTS teams (
            team_id INTEGER PRIMARY KEY,
            abbreviation TEXT NOT NULL,
            name TEXT NOT NULL,
            league TEXT,
            division TEXT,
            park_name TEXT,
            park_factor_runs REAL DEFAULT 1.0,
            park_factor_hr REAL DEFAULT 1.0
        );

        CREATE TABLE IF NOT EXISTS players (
            player_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            team_id INTEGER,
            position TEXT,
            throws TEXT,
            bats TEXT,
            FOREIGN KEY (team_id) REFERENCES teams(team_id)
        );

        -- Daily collected data
        CREATE TABLE IF NOT EXISTS games (
            game_id INTEGER PRIMARY KEY,
            game_date TEXT NOT NULL,
            home_team_id INTEGER NOT NULL,
            away_team_id INTEGER NOT NULL,
            game_time TEXT,
            status TEXT DEFAULT 'scheduled',
            home_score INTEGER,
            away_score INTEGER,
            home_starter_id INTEGER,
            away_starter_id INTEGER,
            venue_name TEXT,
            FOREIGN KEY (home_team_id) REFERENCES teams(team_id),
            FOREIGN KEY (away_team_id) REFERENCES teams(team_id)
        );

        CREATE TABLE IF NOT EXISTS pitcher_stats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            player_id INTEGER NOT NULL,
            stat_date TEXT NOT NULL,
            season INTEGER NOT NULL,
            era REAL, whip REAL, k_per_9 REAL, bb_per_9 REAL,
            fip REAL, xfip REAL, siera REAL, xera REAL, xwoba REAL,
            k_pct REAL, bb_pct REAL,
            gb_pct REAL, fb_pct REAL,
            hard_hit_pct REAL, barrel_pct REAL,
            avg_fastball_velo REAL,
            innings_pitched REAL,
            games_started INTEGER,
            wins INTEGER, losses INTEGER,
            home_era REAL, away_era REAL,
            vs_lhb_ops REAL, vs_rhb_ops REAL,
            last_3_era REAL, last_3_k_per_9 REAL,
            UNIQUE(player_id, stat_date, season)
        );

        CREATE TABLE IF NOT EXISTS team_batting (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            team_id INTEGER NOT NULL,
            stat_date TEXT NOT NULL,
            season INTEGER NOT NULL,
            ops REAL, woba REAL, wrc_plus REAL,
            k_pct REAL, bb_pct REAL, iso REAL, babip REAL,
            runs_per_game REAL,
            vs_lhp_ops REAL, vs_rhp_ops REAL,
            home_ops REAL, away_ops REAL,
            last_7_runs_per_game REAL, last_7_ops REAL,
            last_14_runs_per_game REAL, last_14_ops REAL,
            UNIQUE(team_id, stat_date, season)
        );

        CREATE TABLE IF NOT EXISTS team_bullpen (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            team_id INTEGER NOT NULL,
            stat_date TEXT NOT NULL,
            season INTEGER NOT NULL,
            era REAL, whip REAL, k_per_9 REAL, fip REAL,
            save_pct REAL, innings_pitched REAL,
            last_7_era REAL, last_7_innings REAL,
            UNIQUE(team_id, stat_date, season)
        );

        CREATE TABLE IF NOT EXISTS odds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id INTEGER NOT NULL,
            book TEXT NOT NULL,
            market TEXT NOT NULL,
            outcome TEXT NOT NULL,
            price INTEGER NOT NULL,
            point REAL,
            pulled_at TEXT NOT NULL,
            FOREIGN KEY (game_id) REFERENCES games(game_id)
        );

        CREATE TABLE IF NOT EXISTS weather (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id INTEGER NOT NULL,
            temp_f REAL,
            wind_mph REAL,
            wind_dir TEXT,
            humidity_pct REAL,
            precip_chance REAL,
            dome INTEGER DEFAULT 0,
            pulled_at TEXT NOT NULL,
            FOREIGN KEY (game_id) REFERENCES games(game_id)
        );

        -- Model output
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id INTEGER NOT NULL,
            game_date TEXT NOT NULL,
            model_version TEXT NOT NULL,
            home_win_prob REAL,
            away_win_prob REAL,
            predicted_total REAL,
            confidence INTEGER,
            features_json TEXT,
            created_at TEXT DEFAULT (datetime('now')),
            FOREIGN KEY (game_id) REFERENCES games(game_id)
        );

        -- Betting
        CREATE TABLE IF NOT EXISTS picks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id INTEGER NOT NULL,
            game_date TEXT NOT NULL,
            bet_type TEXT NOT NULL,
            side TEXT NOT NULL,
            odds INTEGER NOT NULL,
            units REAL NOT NULL,
            unit_value REAL NOT NULL,
            stake REAL NOT NULL,
            potential_payout REAL NOT NULL,
            risk_rating INTEGER NOT NULL,
            edge_pct REAL,
            confidence INTEGER,
            reasoning TEXT,
            parlay_legs TEXT,
            result TEXT DEFAULT 'pending',
            actual_payout REAL DEFAULT 0,
            settled_at TEXT,
            mode TEXT DEFAULT 'paper',
            created_at TEXT DEFAULT (datetime('now')),
            FOREIGN KEY (game_id) REFERENCES games(game_id)
        );

        CREATE TABLE IF NOT EXISTS bankroll (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL UNIQUE,
            starting_balance REAL NOT NULL,
            total_staked REAL DEFAULT 0,
            total_won REAL DEFAULT 0,
            total_lost REAL DEFAULT 0,
            ending_balance REAL,
            num_picks INTEGER DEFAULT 0,
            num_wins INTEGER DEFAULT 0,
            num_losses INTEGER DEFAULT 0,
            num_pushes INTEGER DEFAULT 0,
            roi_pct REAL,
            mode TEXT DEFAULT 'paper',
            notes TEXT
        );

        CREATE TABLE IF NOT EXISTS daily_cards (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            card_date TEXT NOT NULL UNIQUE,
            card_json TEXT NOT NULL,
            num_picks INTEGER,
            total_units REAL,
            generated_at TEXT DEFAULT (datetime('now'))
        );

        -- Indexes
        CREATE INDEX IF NOT EXISTS idx_games_date ON games(game_date);
        CREATE INDEX IF NOT EXISTS idx_picks_date ON picks(game_date);
        CREATE INDEX IF NOT EXISTS idx_picks_result ON picks(result);
        CREATE INDEX IF NOT EXISTS idx_odds_game ON odds(game_id);
        CREATE INDEX IF NOT EXISTS idx_predictions_game ON predictions(game_id);
        CREATE INDEX IF NOT EXISTS idx_bankroll_date ON bankroll(date);
    """)

    # Seed initial bankroll if empty
    existing = conn.execute("SELECT count(*) FROM bankroll").fetchone()[0]
    if existing == 0:
        from datetime import date
        conn.execute(
            "INSERT INTO bankroll (date, starting_balance, ending_balance, mode) VALUES (?, ?, ?, ?)",
            (date.today().isoformat(), 300.0, 300.0, "paper"),
        )
        conn.commit()

    conn.close()
    print(f"Database initialized at {DB_PATH}")


if __name__ == "__main__":
    init()
