"""Weather data client — Open-Meteo forecast API (free, no key required)."""

import sys
import os
import sqlite3
from datetime import datetime, timezone

import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    DB_PATH,
    BALLPARK_COORDS,
    BALLPARK_ORIENTATION_DEG,
    DOME_STADIUMS,
)

OPEN_METEO_BASE = "https://api.open-meteo.com/v1/forecast"


# ── helpers ───────────────────────────────────────────────────────────────────

def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _neutral_weather() -> dict:
    """Return neutral / dome-equivalent weather values."""
    return {
        "temp_f":       72.0,
        "wind_mph":     0.0,
        "wind_dir":     "calm",
        "humidity_pct": 50.0,
        "precip_chance": 0.0,
        "dome":         0,
    }


def _c_to_f(celsius: float) -> float:
    return round(celsius * 9 / 5 + 32, 1)


def _kmh_to_mph(kmh: float) -> float:
    return round(kmh * 0.621371, 1)


def _store_weather(game_id: int, weather: dict) -> None:
    """Upsert weather row — one row per game (replace on re-fetch)."""
    now = datetime.now(timezone.utc).isoformat()
    conn = _conn()
    try:
        conn.execute("DELETE FROM weather WHERE game_id = ?", (game_id,))
        conn.execute(
            """
            INSERT INTO weather
                (game_id, temp_f, wind_mph, wind_dir, humidity_pct,
                 precip_chance, dome, pulled_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                game_id,
                weather.get("temp_f"),
                weather.get("wind_mph"),
                weather.get("wind_dir"),
                weather.get("humidity_pct"),
                weather.get("precip_chance"),
                1 if weather.get("dome") else 0,
                now,
            ),
        )
        conn.commit()
    except Exception as exc:
        print(f"[weather_client] ERROR storing weather for game {game_id}: {exc}")
        conn.rollback()
    finally:
        conn.close()


def _parse_game_dt(game_time: str) -> datetime:
    """Parse game_time string to a naive UTC datetime."""
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S%z"):
        try:
            return datetime.strptime(game_time, fmt).replace(tzinfo=None)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(game_time.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        pass
    raise ValueError(f"Cannot parse game_time: {game_time!r}")


def _find_open_meteo_hour(hourly: dict, target_dt: datetime) -> dict | None:
    """Find the hourly slot in the Open-Meteo response closest to target_dt.

    Open-Meteo returns parallel arrays under hourly["time"] (ISO strings,
    no timezone, UTC when timezone=UTC is requested).  Returns a flat dict
    of the matching slot's values, or None if no data.
    """
    times = hourly.get("time", [])
    if not times:
        return None

    best_idx = 0
    best_delta = float("inf")
    for i, t_str in enumerate(times):
        try:
            t_dt = datetime.fromisoformat(t_str)
        except ValueError:
            continue
        delta = abs((t_dt - target_dt).total_seconds())
        if delta < best_delta:
            best_delta = delta
            best_idx = i

    return {
        "temperature_2m":            hourly.get("temperature_2m", [0.0])[best_idx],
        "windspeed_10m":             hourly.get("windspeed_10m", [0.0])[best_idx],
        "winddirection_10m":         hourly.get("winddirection_10m", [0.0])[best_idx],
        "precipitation_probability": hourly.get("precipitation_probability", [0])[best_idx],
        "relativehumidity_2m":       hourly.get("relativehumidity_2m", [50])[best_idx],
    }


# ── public API ────────────────────────────────────────────────────────────────

def classify_wind(wind_speed: float, wind_deg: float, venue_name: str) -> str:
    """Classify wind direction RELATIVE to the playing field.

    Each park has a known compass orientation from home plate to center field
    (BALLPARK_ORIENTATION_DEG). We compute the wind's bearing relative to that
    axis: 0° means wind is blowing FROM home plate TOWARD CF (out to CF),
    180° means wind is blowing IN from CF.

    Returns one of:
        'out_to_cf', 'out_to_lf', 'out_to_rf'   — ball-flight tailwinds
        'in_from_cf', 'in_from_lf', 'in_from_rf' — headwinds
        'crosswind'                              — across the field, minor effect
        'calm'                                    — < 5 mph

    The previous implementation assumed every park faces NE, which was right
    for some (Wrigley, Yankee, Fenway-ish) and wrong for others (Comerica
    faces SE, PNC faces ESE, Globe Life faces NNW). Wrigley's textbook
    "blowing-out-to-LF" wind from the south was incorrectly labeled as
    "out_to_cf" with a uniform multiplier.
    """
    if wind_speed < 5.0:
        return "calm"

    park_orientation = BALLPARK_ORIENTATION_DEG.get(venue_name)
    if park_orientation is None:
        # Fallback: assume NE-facing if unknown
        park_orientation = 45

    # Wind direction in meteorology = direction wind is FROM. So a 180° wind
    # blows from south to north. The direction it's BLOWING TO is (deg + 180) % 360.
    # We want the direction the wind is travelling relative to the home-to-CF axis.
    wind_blowing_to = (wind_deg + 180) % 360
    relative = (wind_blowing_to - park_orientation) % 360

    # Define sectors (45° each) around the field axis
    if relative < 22.5 or relative >= 337.5:
        return "out_to_cf"        # toward CF
    elif 22.5 <= relative < 67.5:
        return "out_to_rf"        # toward RF (CCW from CF when batter faces it)
    elif 67.5 <= relative < 112.5:
        return "crosswind"        # across the field, RF→LF or LF→RF
    elif 112.5 <= relative < 157.5:
        return "in_from_lf"
    elif 157.5 <= relative < 202.5:
        return "in_from_cf"       # blowing in from CF
    elif 202.5 <= relative < 247.5:
        return "in_from_rf"
    elif 247.5 <= relative < 292.5:
        return "crosswind"
    else:  # 292.5 <= relative < 337.5
        return "out_to_lf"


def fetch_game_weather(game_id: int, venue_name: str, game_time: str) -> dict:
    """Fetch weather for a game venue at game time via Open-Meteo (free, no key).

    Parameters
    ----------
    game_id    : int  — DB primary key for the game.
    venue_name : str  — Ballpark name (coords + dome lookup).
    game_time  : str  — ISO-like datetime string, e.g. '2026-04-13 19:05'.

    Returns
    -------
    dict — Keys: temp_f, wind_mph, wind_dir, humidity_pct, precip_chance, dome.
    """
    print(f"[weather_client] Fetching weather for game {game_id} at {venue_name!r} …")

    # ── Dome check ────────────────────────────────────────────────────────────
    if venue_name in DOME_STADIUMS:
        print(f"[weather_client] {venue_name!r} is a dome — returning neutral weather.")
        weather = {**_neutral_weather(), "dome": 1}
        _store_weather(game_id, weather)
        return weather

    # ── Coordinate lookup ─────────────────────────────────────────────────────
    coords = BALLPARK_COORDS.get(venue_name)
    if coords is None:
        print(f"[weather_client] No coordinates for {venue_name!r} — returning neutral weather.")
        weather = _neutral_weather()
        _store_weather(game_id, weather)
        return weather

    lat, lon = coords

    # ── Parse target game time ────────────────────────────────────────────────
    try:
        target_dt = _parse_game_dt(game_time)
    except ValueError as exc:
        print(f"[weather_client] {exc} — returning neutral weather.")
        weather = _neutral_weather()
        _store_weather(game_id, weather)
        return weather

    # ── Call Open-Meteo (free, no API key) ───────────────────────────────────
    params = {
        "latitude":  lat,
        "longitude": lon,
        "hourly":    "temperature_2m,windspeed_10m,winddirection_10m,precipitation_probability,relativehumidity_2m",
        "timezone":  "UTC",
        "forecast_days": 3,
    }
    try:
        resp = requests.get(OPEN_METEO_BASE, params=params, timeout=10)
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        print(f"[weather_client] ERROR calling Open-Meteo API: {exc}")
        weather = _neutral_weather()
        _store_weather(game_id, weather)
        return weather

    # ── Find hourly slot closest to game time ─────────────────────────────────
    hourly = payload.get("hourly", {})
    slot = _find_open_meteo_hour(hourly, target_dt)
    if not slot:
        print("[weather_client] No hourly data returned — falling back to neutral weather.")
        weather = _neutral_weather()
        _store_weather(game_id, weather)
        return weather

    temp_f   = _c_to_f(slot["temperature_2m"])
    wind_mph = _kmh_to_mph(slot["windspeed_10m"])
    wind_deg = slot["winddirection_10m"]
    humidity = float(slot["relativehumidity_2m"])
    precip   = float(slot["precipitation_probability"])  # already 0–100

    wind_dir = classify_wind(wind_mph, wind_deg, venue_name)

    weather = {
        "temp_f":        temp_f,
        "wind_mph":      wind_mph,
        "wind_dir":      wind_dir,
        "humidity_pct":  humidity,
        "precip_chance": precip,
        "dome":          0,
    }

    print(
        f"[weather_client] {venue_name}: {temp_f}°F, "
        f"{wind_mph} mph {wind_dir}, {humidity}% humidity, {precip}% precip"
    )
    _store_weather(game_id, weather)
    return weather
