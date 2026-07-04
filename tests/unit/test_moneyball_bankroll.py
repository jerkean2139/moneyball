"""
Unit tests for moneyball/strategy/bankroll.py — daily-limit enforcement and
the DB-backed bankroll helpers (get_current_bankroll, record_daily).
"""

import sqlite3
from datetime import date, timedelta

import pytest

from strategy.bankroll import (
    enforce_limits,
    get_current_bankroll,
    get_daily_limits,
    record_daily,
)


@pytest.fixture
def isolated_bankroll_db(tmp_path, monkeypatch):
    """Build a fresh bankroll table and re-point strategy.bankroll at it."""
    db = tmp_path / "moneyball.db"
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE bankroll (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL UNIQUE,
            starting_balance REAL,
            total_staked REAL DEFAULT 0,
            num_picks INTEGER DEFAULT 0,
            ending_balance REAL,
            mode TEXT DEFAULT 'paper'
        );
    """)
    conn.commit()
    conn.close()

    import strategy.bankroll as bankroll_mod
    monkeypatch.setattr(bankroll_mod, "DB_PATH", str(db))
    return str(db)


class TestGetDailyLimits:
    def test_structure(self):
        limits = get_daily_limits(1000.0)
        assert "max_total_stake" in limits
        assert "max_single_stake" in limits
        assert "unit_value" in limits
        assert "max_picks" in limits
        assert "max_parlays" in limits

    def test_total_exposure_15pct(self):
        # MAX_DAILY_EXPOSURE_PCT was tightened from 0.50 to 0.15 in PR #1's
        # audit work — uncapped 50% was bankroll-threatening on losing slates
        # and not justified until closed-loop CLV calibration accumulates.
        limits = get_daily_limits(1000.0)
        assert limits["max_total_stake"] == 150.0  # 15% of bankroll

    def test_single_bet_capped(self):
        # MAX_SINGLE_BET is fixed at $25 regardless of bankroll
        limits = get_daily_limits(10_000.0)
        assert limits["max_single_stake"] == 25.0


class TestEnforceLimits:
    def _pick(self, stake, risk=3, edge=0.05, bet_type="moneyline"):
        return {
            "stake": stake,
            "risk_rating": risk,
            "edge_pct": edge,
            "bet_type": bet_type,
        }

    def test_empty_returns_empty(self):
        assert enforce_limits([], get_daily_limits(1000)) == []

    def test_picks_under_limits_all_approved(self):
        limits = get_daily_limits(1000)
        picks = [self._pick(10), self._pick(15), self._pick(20)]
        approved = enforce_limits(picks, limits)
        assert len(approved) == 3

    def test_low_risk_picks_kept_first(self):
        """When picks must be trimmed, lower risk wins."""
        limits = {
            "max_total_stake": 25,
            "max_single_stake": 25,
            "unit_value": 5,
            "max_picks": 5,
            "max_parlays": 0,
        }
        picks = [
            self._pick(10, risk=4),  # high risk
            self._pick(10, risk=1),  # lock
            self._pick(10, risk=2),  # strong
        ]
        approved = enforce_limits(picks, limits)
        # Total stake budget is $25 — 2 picks fit; lower risk should survive
        kept_risks = sorted(p["risk_rating"] for p in approved)
        assert kept_risks == [1, 2]

    def test_total_stake_cap_enforced(self):
        limits = {
            "max_total_stake": 50,
            "max_single_stake": 25,
            "unit_value": 5,
            "max_picks": 10,
            "max_parlays": 0,
        }
        picks = [self._pick(20) for _ in range(10)]
        approved = enforce_limits(picks, limits)
        total = sum(p["stake"] for p in approved)
        assert total <= 50

    def test_single_stake_capped_in_place(self):
        """A pick whose stake exceeds max_single_stake is reduced, not dropped."""
        limits = {
            "max_total_stake": 1000,
            "max_single_stake": 25,
            "unit_value": 5,
            "max_picks": 10,
            "max_parlays": 0,
        }
        approved = enforce_limits([self._pick(100)], limits)
        assert len(approved) == 1
        assert approved[0]["stake"] == 25

    def test_parlay_count_capped(self):
        limits = {
            "max_total_stake": 1000,
            "max_single_stake": 25,
            "unit_value": 5,
            "max_picks": 10,
            "max_parlays": 1,
        }
        picks = [
            self._pick(10, bet_type="parlay"),
            self._pick(10, bet_type="parlay"),
            self._pick(10, bet_type="parlay"),
        ]
        approved = enforce_limits(picks, limits)
        parlays = [p for p in approved if p["bet_type"] == "parlay"]
        assert len(parlays) <= 1

    def test_higher_edge_breaks_risk_tie(self):
        """Among same-risk picks, higher edge_pct should be preferred."""
        limits = {
            "max_total_stake": 10,
            "max_single_stake": 25,
            "unit_value": 5,
            "max_picks": 5,
            "max_parlays": 0,
        }
        picks = [
            self._pick(10, risk=2, edge=0.05),
            self._pick(10, risk=2, edge=0.20),
        ]
        approved = enforce_limits(picks, limits)
        # Only one fits — must be the higher-edge one
        assert len(approved) == 1
        assert approved[0]["edge_pct"] == 0.20


class TestGetCurrentBankroll:
    def test_falls_back_to_initial_when_no_history(self, isolated_bankroll_db):
        from strategy.bankroll import get_current_bankroll
        from config import INITIAL_BANKROLL
        assert get_current_bankroll() == INITIAL_BANKROLL

    def test_uses_yesterdays_ending_balance(self, isolated_bankroll_db):
        from strategy.bankroll import get_current_bankroll
        yesterday = (date.today() - timedelta(days=1)).isoformat()
        conn = sqlite3.connect(isolated_bankroll_db)
        conn.execute(
            "INSERT INTO bankroll (date, starting_balance, ending_balance) "
            "VALUES (?, ?, ?)",
            (yesterday, 300.0, 350.0),
        )
        conn.commit()
        conn.close()
        assert get_current_bankroll() == 350.0

    def test_uses_todays_starting_when_already_run(self, isolated_bankroll_db):
        """When pipeline runs twice in a day, the second call must NOT compound."""
        from strategy.bankroll import get_current_bankroll
        today = date.today().isoformat()
        conn = sqlite3.connect(isolated_bankroll_db)
        conn.execute(
            "INSERT INTO bankroll (date, starting_balance, ending_balance) "
            "VALUES (?, ?, ?)",
            (today, 400.0, 380.0),
        )
        conn.commit()
        conn.close()
        # Returns starting (400), not ending (380) — re-runs use same start
        assert get_current_bankroll() == 400.0


class TestRecordDaily:
    def test_first_call_inserts(self, isolated_bankroll_db):
        from strategy.bankroll import record_daily
        today = date.today().isoformat()
        picks = [{"stake": 10}, {"stake": 15}]
        record_daily(today, picks, bankroll=300.0, mode="paper")

        conn = sqlite3.connect(isolated_bankroll_db)
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM bankroll WHERE date = ?", (today,)
        ).fetchone()
        conn.close()
        assert row["starting_balance"] == 300.0
        assert row["total_staked"] == 25.0
        assert row["num_picks"] == 2
        assert row["ending_balance"] == 275.0
        assert row["mode"] == "paper"

    def test_second_call_updates_in_place(self, isolated_bankroll_db):
        """Re-running the pipeline must not change starting_balance, only stakes."""
        from strategy.bankroll import record_daily
        today = date.today().isoformat()

        record_daily(today, [{"stake": 5}], bankroll=300.0, mode="paper")
        record_daily(today, [{"stake": 10}, {"stake": 5}], bankroll=999.0, mode="real")

        conn = sqlite3.connect(isolated_bankroll_db)
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM bankroll WHERE date = ?", (today,)
        ).fetchone()
        conn.close()
        # starting_balance pinned from first call; stakes updated
        assert row["starting_balance"] == 300.0
        assert row["total_staked"] == 15.0
        assert row["num_picks"] == 2
        assert row["mode"] == "real"

    def test_empty_picks_no_stake(self, isolated_bankroll_db):
        from strategy.bankroll import record_daily
        today = date.today().isoformat()
        record_daily(today, [], bankroll=300.0)

        conn = sqlite3.connect(isolated_bankroll_db)
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM bankroll WHERE date = ?", (today,)
        ).fetchone()
        conn.close()
        assert row["total_staked"] == 0
        assert row["ending_balance"] == 300.0
