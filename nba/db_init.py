"""NBA Moneyball — Database table initialization."""
import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "moneyball.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS nba_teams (
    team_id     INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    abbreviation TEXT NOT NULL,
    city        TEXT,
    conference  TEXT,
    division    TEXT
);

CREATE TABLE IF NOT EXISTS nba_games (
    game_id      TEXT PRIMARY KEY,
    game_date    TEXT NOT NULL,
    home_team_id INTEGER NOT NULL,
    away_team_id INTEGER NOT NULL,
    game_time    TEXT,
    status       TEXT DEFAULT 'Scheduled',
    home_score   INTEGER,
    away_score   INTEGER,
    series_game  INTEGER DEFAULT 0,
    created_at   TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS nba_team_stats (
    team_id     INTEGER NOT NULL,
    stat_date   TEXT NOT NULL,
    season      TEXT NOT NULL,
    ortg        REAL,
    drtg        REAL,
    net_rtg     REAL,
    pace        REAL,
    w           INTEGER DEFAULT 0,
    l           INTEGER DEFAULT 0,
    last10_w    INTEGER DEFAULT 0,
    last10_l    INTEGER DEFAULT 0,
    rest_days   INTEGER DEFAULT 2,
    b2b         INTEGER DEFAULT 0,
    PRIMARY KEY (team_id, stat_date)
);

CREATE TABLE IF NOT EXISTS nba_predictions (
    game_id          TEXT PRIMARY KEY,
    game_date        TEXT,
    model_version    TEXT,
    predicted_spread REAL,
    predicted_total  REAL,
    home_win_prob    REAL,
    confidence       INTEGER,
    features_json    TEXT
);
"""


def init_nba_tables() -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()
    print("[nba_db] Tables initialized")


if __name__ == "__main__":
    init_nba_tables()
