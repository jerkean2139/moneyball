"""NBA data client — nba_api wrapper for schedule, scores, and team stats."""
import sys, os, sqlite3, time
from datetime import date, datetime, timezone, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from nba.config import DB_PATH, SEASON

import requests as _req

# nba_api endpoints
from nba_api.stats.endpoints import leaguedashteamstats, leaguegamelog, teamgamelogs
from nba_api.live.nba.endpoints import scoreboard as live_scoreboard


# ── helpers ───────────────────────────────────────────────────────────────────

def _parse_series_game(val) -> int:
    """Parse series game number from NBA API — can be 'Game 1', '1', 0, etc."""
    if not val:
        return 0
    try:
        return int(val)
    except (ValueError, TypeError):
        s = str(val).strip()
        for part in s.split():
            try:
                return int(part)
            except ValueError:
                continue
        return 0


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


NBA_TEAM_IDS = {
    1610612737: ("ATL","Atlanta Hawks","Atlanta","East","Southeast"),
    1610612738: ("BOS","Boston Celtics","Boston","East","Atlantic"),
    1610612751: ("BKN","Brooklyn Nets","Brooklyn","East","Atlantic"),
    1610612766: ("CHA","Charlotte Hornets","Charlotte","East","Southeast"),
    1610612741: ("CHI","Chicago Bulls","Chicago","East","Central"),
    1610612739: ("CLE","Cleveland Cavaliers","Cleveland","East","Central"),
    1610612742: ("DAL","Dallas Mavericks","Dallas","West","Southwest"),
    1610612743: ("DEN","Denver Nuggets","Denver","West","Northwest"),
    1610612765: ("DET","Detroit Pistons","Detroit","East","Central"),
    1610612744: ("GSW","Golden State Warriors","Golden State","West","Pacific"),
    1610612745: ("HOU","Houston Rockets","Houston","West","Southwest"),
    1610612754: ("IND","Indiana Pacers","Indiana","East","Central"),
    1610612746: ("LAC","LA Clippers","LA","West","Pacific"),
    1610612747: ("LAL","Los Angeles Lakers","Los Angeles","West","Pacific"),
    1610612763: ("MEM","Memphis Grizzlies","Memphis","West","Southwest"),
    1610612748: ("MIA","Miami Heat","Miami","East","Southeast"),
    1610612749: ("MIL","Milwaukee Bucks","Milwaukee","East","Central"),
    1610612750: ("MIN","Minnesota Timberwolves","Minnesota","West","Northwest"),
    1610612740: ("NOP","New Orleans Pelicans","New Orleans","West","Southwest"),
    1610612752: ("NYK","New York Knicks","New York","East","Atlantic"),
    1610612760: ("OKC","Oklahoma City Thunder","Oklahoma City","West","Northwest"),
    1610612753: ("ORL","Orlando Magic","Orlando","East","Southeast"),
    1610612755: ("PHI","Philadelphia 76ers","Philadelphia","East","Atlantic"),
    1610612756: ("PHX","Phoenix Suns","Phoenix","West","Pacific"),
    1610612757: ("POR","Portland Trail Blazers","Portland","West","Northwest"),
    1610612758: ("SAC","Sacramento Kings","Sacramento","West","Pacific"),
    1610612759: ("SAS","San Antonio Spurs","San Antonio","West","Southwest"),
    1610612761: ("TOR","Toronto Raptors","Toronto","East","Atlantic"),
    1610612762: ("UTA","Utah Jazz","Utah","West","Northwest"),
    1610612764: ("WAS","Washington Wizards","Washington","East","Southeast"),
}
ABBR_TO_ID = {v[0]: k for k, v in NBA_TEAM_IDS.items()}


def seed_nba_teams() -> None:
    conn = _conn()
    for tid, (abbr, name, city, conf, div) in NBA_TEAM_IDS.items():
        conn.execute(
            """INSERT OR REPLACE INTO nba_teams
               (team_id,name,abbreviation,city,conference,division)
               VALUES (?,?,?,?,?,?)""",
            (tid, name, abbr, city, conf, div),
        )
    conn.commit()
    conn.close()
    print(f"[nba_client] Seeded {len(NBA_TEAM_IDS)} teams")


# ── Schedule ──────────────────────────────────────────────────────────────────

def fetch_nba_schedule(game_date: str) -> list[dict]:
    """Fetch today's NBA games from the live scoreboard."""
    print(f"[nba_client] Fetching schedule for {game_date}…")
    try:
        sb = live_scoreboard.ScoreBoard()
        data = sb.get_dict()
    except Exception as exc:
        print(f"[nba_client] Scoreboard error: {exc}")
        return []

    games = []
    conn = _conn()
    today = data.get("scoreboard", {})

    for g in today.get("games", []):
        gid        = g.get("gameId", "")
        status_txt = g.get("gameStatusText", "")
        game_date_api = g.get("gameEt", "")[:10]

        if game_date_api and game_date_api != game_date:
            continue

        home = g.get("homeTeam", {})
        away = g.get("awayTeam", {})
        home_id = home.get("teamId")
        away_id = away.get("teamId")

        home_score = home.get("score")
        away_score = away.get("score")
        try:
            home_score = int(home_score) if home_score else None
            away_score = int(away_score) if away_score else None
        except Exception:
            home_score = away_score = None

        # Convert game time
        game_time_utc = g.get("gameTimeUTC", "")

        game_dict = {
            "game_id":      gid,
            "game_date":    game_date,
            "home_team_id": home_id,
            "away_team_id": away_id,
            "game_time":    game_time_utc,
            "status":       status_txt,
            "home_score":   home_score,
            "away_score":   away_score,
            "series_game":  _parse_series_game(g.get("seriesGameNumber", 0)),
            "home_abbr":    home.get("teamTricode", ""),
            "away_abbr":    away.get("teamTricode", ""),
        }
        games.append(game_dict)

        conn.execute(
            """INSERT INTO nba_games
               (game_id,game_date,home_team_id,away_team_id,game_time,
                status,home_score,away_score,series_game)
               VALUES (?,?,?,?,?,?,?,?,?)
               ON CONFLICT(game_id) DO UPDATE SET
                 status=excluded.status,
                 home_score=excluded.home_score,
                 away_score=excluded.away_score,
                 game_time=excluded.game_time""",
            (gid, game_date, home_id, away_id, game_time_utc,
             status_txt, home_score, away_score, game_dict["series_game"]),
        )

    conn.commit()
    conn.close()
    print(f"[nba_client] {len(games)} games for {game_date}")
    return games


# ── Team Stats ────────────────────────────────────────────────────────────────

def fetch_nba_team_stats(stat_date: str = None) -> dict:
    """Fetch season + last-10 advanced stats for all 30 teams."""
    if not stat_date:
        stat_date = date.today().isoformat()
    print(f"[nba_client] Fetching NBA team stats ({SEASON})…")

    try:
        season_df = leaguedashteamstats.LeagueDashTeamStats(
            season=SEASON,
            measure_type_detailed_defense="Advanced",
            per_mode_detailed="PerGame",
        ).get_data_frames()[0]
        time.sleep(0.8)
        last10_df = leaguedashteamstats.LeagueDashTeamStats(
            season=SEASON,
            measure_type_detailed_defense="Base",
            per_mode_detailed="PerGame",
            last_n_games=10,
        ).get_data_frames()[0]
    except Exception as exc:
        print(f"[nba_client] Team stats error: {exc}")
        return {}

    last10_map = {}
    for _, row in last10_df.iterrows():
        last10_map[int(row["TEAM_ID"])] = {
            "w": int(row.get("W", 0) or 0),
            "l": int(row.get("L", 0) or 0),
        }

    conn = _conn()
    stats: dict = {}

    for _, row in season_df.iterrows():
        tid  = int(row["TEAM_ID"])
        l10  = last10_map.get(tid, {"w": 0, "l": 0})
        ortg = float(row.get("OFF_RATING") or row.get("E_OFF_RATING") or 110.0)
        drtg = float(row.get("DEF_RATING") or row.get("E_DEF_RATING") or 110.0)
        pace = float(row.get("PACE") or row.get("E_PACE") or 99.0)

        s = {
            "team_id":  tid,
            "ortg":     ortg,
            "drtg":     drtg,
            "net_rtg":  ortg - drtg,
            "pace":     pace,
            "w":        int(row.get("W", 0) or 0),
            "l":        int(row.get("L", 0) or 0),
            "last10_w": l10["w"],
            "last10_l": l10["l"],
        }
        stats[tid] = s

        conn.execute(
            """INSERT OR REPLACE INTO nba_team_stats
               (team_id,stat_date,season,ortg,drtg,net_rtg,pace,w,l,last10_w,last10_l)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (tid, stat_date, SEASON,
             s["ortg"], s["drtg"], s["net_rtg"], s["pace"],
             s["w"], s["l"], s["last10_w"], s["last10_l"]),
        )

    conn.commit()
    conn.close()
    print(f"[nba_client] Stored stats for {len(stats)} teams")
    return stats


def load_nba_team_stats(stat_date: str = None) -> dict:
    """Load team stats from DB. Falls back to fetching if not available."""
    if not stat_date:
        stat_date = date.today().isoformat()
    conn = _conn()
    rows = conn.execute(
        "SELECT * FROM nba_team_stats WHERE stat_date <= ? ORDER BY stat_date DESC LIMIT 30",
        (stat_date,),
    ).fetchall()
    conn.close()
    if not rows:
        return fetch_nba_team_stats(stat_date)
    return {r["team_id"]: dict(r) for r in rows}


def get_rest_days(team_id: int, game_date: str) -> int:
    """Days since this team's last game (capped at 5)."""
    conn = _conn()
    row = conn.execute(
        """SELECT MAX(game_date) as last_game FROM nba_games
           WHERE (home_team_id=? OR away_team_id=?)
             AND game_date < ?
             AND status NOT IN ('Scheduled','Pre-Game')""",
        (team_id, team_id, game_date),
    ).fetchone()
    conn.close()
    if not row or not row["last_game"]:
        return 3  # assume normal rest if unknown
    try:
        last = date.fromisoformat(row["last_game"])
        today = date.fromisoformat(game_date)
        return min(5, (today - last).days)
    except Exception:
        return 3


def fetch_nba_results(game_date: str) -> list[dict]:
    """Fetch final scores for a given date."""
    games = fetch_nba_schedule(game_date)
    return [g for g in games if g["home_score"] is not None]
