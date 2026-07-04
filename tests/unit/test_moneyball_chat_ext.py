"""
Tests for the moneyball chat module's new pieces:
- _fetch_alltime_health: aggregates ALL settled picks (not just 14-day)
- _format_health: leaderboard rendering
- /placed parser in notifications.py — handles odd phrasing like
  "BOS at NYY ML at -135" where "at" appears multiple times
"""
import importlib.util
import os
import sqlite3
import sys

import pytest


def _moneyball_notifications():
    """Load moneyball's notifications.py by absolute path. Both donna/ and
    moneyball/ have a 'notifications' module and sys.path order can shift
    between standalone and full-suite runs, so we sidestep name resolution."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    path = os.path.join(repo_root, "notifications.py")
    spec = importlib.util.spec_from_file_location("moneyball_notifications", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["moneyball_notifications"] = module
    spec.loader.exec_module(module)
    return module


PICKS_SCHEMA = """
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
        created_at TEXT DEFAULT (datetime('now'))
    )
"""


@pytest.fixture
def picks_conn(tmp_path):
    db = tmp_path / "moneyball.db"
    conn = sqlite3.connect(str(db))
    conn.executescript(PICKS_SCHEMA)
    conn.row_factory = sqlite3.Row
    conn.commit()
    return conn


def _insert(conn, **fields):
    defaults = {
        "game_id": 1, "game_date": "2026-04-15", "bet_type": "moneyline",
        "side": "BOS ML", "odds": -110, "units": 2.0, "unit_value": 5.0,
        "stake": 10.0, "potential_payout": 19.09, "risk_rating": 2,
        "edge_pct": 0.05, "confidence": 60, "reasoning": "",
        "result": "pending", "actual_payout": 0, "mode": "real",
    }
    defaults.update(fields)
    cols = ", ".join(defaults.keys())
    ph = ", ".join("?" for _ in defaults)
    conn.execute(f"INSERT INTO picks ({cols}) VALUES ({ph})", list(defaults.values()))
    conn.commit()


class TestFetchAlltimeHealth:
    def test_aggregates_by_bet_type(self, picks_conn):
        from chat import _fetch_alltime_health
        _insert(picks_conn, bet_type="moneyline", result="won",
                stake=10, actual_payout=19.09, units=2)
        _insert(picks_conn, bet_type="moneyline", result="lost",
                stake=10, actual_payout=0, units=2)
        _insert(picks_conn, bet_type="totals", result="won",
                stake=5, actual_payout=9.55, units=1)

        health = _fetch_alltime_health(picks_conn)
        assert health["moneyline"]["w"] == 1
        assert health["moneyline"]["l"] == 1
        assert health["totals"]["w"] == 1

    def test_pending_picks_excluded(self, picks_conn):
        from chat import _fetch_alltime_health
        _insert(picks_conn, result="pending")
        _insert(picks_conn, result="won", actual_payout=19.09)

        health = _fetch_alltime_health(picks_conn)
        # Only the won pick counts
        total = sum(rec["w"] + rec["l"] + rec["p"]
                    for rec in health.values())
        assert total == 1

    def test_pnl_calculation(self, picks_conn):
        from chat import _fetch_alltime_health
        _insert(picks_conn, bet_type="ml", result="won",
                stake=10, actual_payout=19.09)
        _insert(picks_conn, bet_type="ml", result="lost",
                stake=10, actual_payout=0)

        health = _fetch_alltime_health(picks_conn)
        # Won: +9.09, Lost: -10.00 → -0.91
        assert health["ml"]["pnl"] == pytest.approx(-0.91, abs=0.01)

    def test_units_tracked(self, picks_conn):
        from chat import _fetch_alltime_health
        _insert(picks_conn, bet_type="ml", result="won", units=2)
        _insert(picks_conn, bet_type="ml", result="lost", units=3)

        health = _fetch_alltime_health(picks_conn)
        assert health["ml"]["units"] == -1.0  # +2 won -3 lost

    def test_includes_picks_older_than_14_days(self, picks_conn):
        """Key contract: all-time should include picks 14_day misses."""
        from chat import _fetch_14day_health, _fetch_alltime_health
        # Pick from 30 days ago
        _insert(picks_conn, game_date="2026-03-25", result="won",
                stake=10, actual_payout=19.09)

        all_time = _fetch_alltime_health(picks_conn)
        recent = _fetch_14day_health(picks_conn)

        assert all_time["moneyline"]["w"] == 1
        assert "moneyline" not in recent  # outside 14-day window


class TestFormatHealth:
    def test_renders_overall_line(self):
        from chat import _format_health
        health = {
            "moneyline": {"w": 5, "l": 3, "p": 1, "pnl": 25.50, "units": 4.5,
                          "staked": 50},
            "totals":    {"w": 2, "l": 4, "p": 0, "pnl": -15.0, "units": -2.0,
                          "staked": 30},
        }
        out = _format_health(health, "all-time")
        assert "moneyline" in out
        assert "totals" in out
        assert "overall" in out
        # Overall: 7W-7L-1P
        assert "7W-7L" in out

    def test_empty_health_message(self):
        from chat import _format_health
        out = _format_health({}, "14-day")
        assert "No 14-day" in out or "No data" in out.lower()

    def test_warning_flag_for_cold_streak(self):
        """Bet types under 45% with >=5 settled picks get a flag."""
        from chat import _format_health
        # 1W 5L = 16.7% — should flag
        health = {"props": {"w": 1, "l": 5, "p": 0, "pnl": -25, "units": -4,
                            "staked": 50}}
        out = _format_health(health, "all-time")
        assert "⚠️" in out or "[!]" in out


class TestPlacedParser:
    def test_basic_parse(self):
        _parse_placed_command = _moneyball_notifications()._parse_placed_command
        result = _parse_placed_command("/placed BOS ML at -135")
        assert result == ("BOS ML", -135)

    def test_positive_odds(self):
        _parse_placed_command = _moneyball_notifications()._parse_placed_command
        result = _parse_placed_command("/placed Yankees over 8.5 at +110")
        assert result == ("Yankees over 8.5", 110)

    def test_handles_at_in_description(self):
        """The bet description can include the word 'at' for matchups."""
        _parse_placed_command = _moneyball_notifications()._parse_placed_command
        result = _parse_placed_command("/placed BOS at NYY ML at -150")
        assert result == ("BOS at NYY ML", -150)

    def test_no_at_returns_none(self):
        _parse_placed_command = _moneyball_notifications()._parse_placed_command
        assert _parse_placed_command("/placed BOS ML -135") is None

    def test_no_args_returns_none(self):
        _parse_placed_command = _moneyball_notifications()._parse_placed_command
        assert _parse_placed_command("/placed") is None

    def test_empty_description_returns_none(self):
        _parse_placed_command = _moneyball_notifications()._parse_placed_command
        assert _parse_placed_command("/placed at -135") is None

    def test_case_insensitive_at(self):
        _parse_placed_command = _moneyball_notifications()._parse_placed_command
        result = _parse_placed_command("/placed BOS ML AT -135")
        assert result == ("BOS ML", -135)

    def test_extra_whitespace_tolerated(self):
        _parse_placed_command = _moneyball_notifications()._parse_placed_command
        result = _parse_placed_command("/placed   BOS ML   at   -135   ")
        assert result == ("BOS ML", -135)


class TestPromptFormatters:
    def test_placed_prompt_includes_bet_and_odds(self):
        _format_placed_prompt = _moneyball_notifications()._format_placed_prompt
        prompt = _format_placed_prompt("BOS ML", -135)
        assert "BOS ML" in prompt
        assert "-135" in prompt
        # Mentions key analysis elements
        assert "edge" in prompt.lower()
        assert "kelly" in prompt.lower()

    def test_math_prompt_includes_bet(self):
        _format_math_prompt = _moneyball_notifications()._format_math_prompt
        prompt = _format_math_prompt("BOS F5 ML")
        assert "BOS F5 ML" in prompt
        assert "implied" in prompt.lower()
        assert "kelly" in prompt.lower()
