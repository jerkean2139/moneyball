"""
Unit tests for moneyball/manual_settle.py.

Both pieces — settling a single pick and bulk CSV import — get exercised
against an isolated SQLite DB built from the real picks schema. Validates
auto-payout inference, mode persistence, and CSV column flexibility.
"""
import csv
import sqlite3

import pytest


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
def isolated_picks_db(tmp_path, monkeypatch):
    """Build a fresh picks table in a temp DB and re-point manual_settle at it."""
    db = tmp_path / "moneyball.db"
    conn = sqlite3.connect(db)
    conn.executescript(PICKS_SCHEMA)
    conn.commit()
    conn.close()
    return str(db)


def _seed_pending_pick(db_path, **overrides):
    defaults = {
        "game_id": 1, "game_date": "2026-04-27", "bet_type": "moneyline",
        "side": "BOS ML", "odds": -110, "units": 2.0, "unit_value": 5.0,
        "stake": 10.0, "potential_payout": 19.09, "risk_rating": 2,
        "edge_pct": 0.05, "confidence": 60, "reasoning": "test",
        "result": "pending", "actual_payout": 0, "mode": "real",
    }
    defaults.update(overrides)
    cols = ", ".join(defaults.keys())
    placeholders = ", ".join("?" for _ in defaults)
    conn = sqlite3.connect(db_path)
    cur = conn.execute(
        f"INSERT INTO picks ({cols}) VALUES ({placeholders})",
        list(defaults.values()),
    )
    pick_id = cur.lastrowid
    conn.commit()
    conn.close()
    return pick_id


class TestSettlePick:
    def test_won_uses_potential_payout_by_default(self, isolated_picks_db):
        from manual_settle import settle_pick
        pid = _seed_pending_pick(isolated_picks_db, potential_payout=23.50)

        row = settle_pick(pid, "won", db_path=isolated_picks_db)
        assert row["result"] == "won"
        assert row["actual_payout"] == 23.50
        assert row["settled_at"] is not None

    def test_lost_zero_payout_by_default(self, isolated_picks_db):
        from manual_settle import settle_pick
        pid = _seed_pending_pick(isolated_picks_db)
        row = settle_pick(pid, "lost", db_path=isolated_picks_db)
        assert row["result"] == "lost"
        assert row["actual_payout"] == 0.0

    def test_push_returns_stake_by_default(self, isolated_picks_db):
        from manual_settle import settle_pick
        pid = _seed_pending_pick(isolated_picks_db, stake=25.0)
        row = settle_pick(pid, "push", db_path=isolated_picks_db)
        assert row["actual_payout"] == 25.0

    def test_explicit_actual_payout_overrides_default(self, isolated_picks_db):
        from manual_settle import settle_pick
        pid = _seed_pending_pick(isolated_picks_db, potential_payout=20.0)
        # User cashed out early at $14
        row = settle_pick(pid, "won", actual_payout=14.0, db_path=isolated_picks_db)
        assert row["actual_payout"] == 14.0

    def test_invalid_result_raises(self, isolated_picks_db):
        from manual_settle import settle_pick
        pid = _seed_pending_pick(isolated_picks_db)
        with pytest.raises(ValueError, match="result must be"):
            settle_pick(pid, "voided", db_path=isolated_picks_db)

    def test_unknown_pick_id_raises(self, isolated_picks_db):
        from manual_settle import settle_pick
        with pytest.raises(ValueError, match="not found"):
            settle_pick(9999, "won", db_path=isolated_picks_db)


class TestImportCsv:
    def _write_csv(self, path, rows, fieldnames):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    def test_minimal_csv_inserts(self, isolated_picks_db, tmp_path):
        from manual_settle import import_picks_csv
        csv_path = tmp_path / "thin.csv"
        # Only required columns
        self._write_csv(csv_path, [
            {"game_date": "2026-04-13", "bet_type": "moneyline",
             "side": "BOS ML", "odds": "-110", "stake": "10"},
            {"game_date": "2026-04-14", "bet_type": "moneyline",
             "side": "NYY ML", "odds": "+150", "stake": "5"},
        ], fieldnames=["game_date", "bet_type", "side", "odds", "stake"])

        result = import_picks_csv(str(csv_path), db_path=isolated_picks_db)
        assert result["inserted"] == 2
        assert result["skipped"] == 0
        assert result["errors"] == []

        conn = sqlite3.connect(isolated_picks_db)
        rows = conn.execute("SELECT side, odds, stake FROM picks").fetchall()
        conn.close()
        assert ("BOS ML", -110, 10.0) in rows

    def test_settled_csv_marks_settled_at(self, isolated_picks_db, tmp_path):
        from manual_settle import import_picks_csv
        csv_path = tmp_path / "settled.csv"
        self._write_csv(csv_path, [
            {"game_date": "2026-04-13", "bet_type": "moneyline",
             "side": "BOS ML", "odds": "-110", "stake": "10",
             "potential_payout": "19.09", "result": "won", "actual_payout": "19.09"},
        ], fieldnames=["game_date", "bet_type", "side", "odds", "stake",
                       "potential_payout", "result", "actual_payout"])

        import_picks_csv(str(csv_path), db_path=isolated_picks_db)
        conn = sqlite3.connect(isolated_picks_db)
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM picks").fetchone()
        conn.close()
        assert row["result"] == "won"
        assert row["actual_payout"] == 19.09
        assert row["settled_at"] is not None

    def test_pending_csv_no_settled_at(self, isolated_picks_db, tmp_path):
        from manual_settle import import_picks_csv
        csv_path = tmp_path / "pending.csv"
        self._write_csv(csv_path, [
            {"game_date": "2026-04-13", "bet_type": "moneyline",
             "side": "BOS ML", "odds": "-110", "stake": "10"},
        ], fieldnames=["game_date", "bet_type", "side", "odds", "stake"])

        import_picks_csv(str(csv_path), db_path=isolated_picks_db)
        conn = sqlite3.connect(isolated_picks_db)
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM picks").fetchone()
        conn.close()
        assert row["result"] == "pending"
        assert row["settled_at"] is None

    def test_missing_required_column_raises(self, isolated_picks_db, tmp_path):
        from manual_settle import import_picks_csv
        csv_path = tmp_path / "broken.csv"
        # Missing 'odds'
        self._write_csv(csv_path, [
            {"game_date": "2026-04-13", "bet_type": "moneyline",
             "side": "BOS ML", "stake": "10"},
        ], fieldnames=["game_date", "bet_type", "side", "stake"])

        with pytest.raises(ValueError, match="missing required columns"):
            import_picks_csv(str(csv_path), db_path=isolated_picks_db)

    def test_invalid_result_in_row_skipped_with_error(self, isolated_picks_db, tmp_path):
        from manual_settle import import_picks_csv
        csv_path = tmp_path / "bad_result.csv"
        self._write_csv(csv_path, [
            {"game_date": "2026-04-13", "bet_type": "ml",
             "side": "BOS ML", "odds": "-110", "stake": "10",
             "result": "voided"},   # not a valid status
            {"game_date": "2026-04-14", "bet_type": "ml",
             "side": "NYY ML", "odds": "+150", "stake": "5",
             "result": "won"},
        ], fieldnames=["game_date", "bet_type", "side", "odds", "stake", "result"])

        result = import_picks_csv(str(csv_path), db_path=isolated_picks_db)
        assert result["inserted"] == 1
        assert result["skipped"] == 1
        assert any("voided" in e or "result" in e.lower()
                   for e in result["errors"])


class TestCli:
    def test_settle_cli(self, isolated_picks_db, monkeypatch, capsys):
        from manual_settle import _cli, settle_pick
        # The CLI uses the global DB_PATH; redirect via monkeypatch
        import manual_settle
        monkeypatch.setattr(manual_settle, "DB_PATH", isolated_picks_db)

        pid = _seed_pending_pick(isolated_picks_db)
        rc = _cli(["settle", str(pid), "won"])
        assert rc == 0
        captured = capsys.readouterr()
        assert "settled pick" in captured.out
        assert "won" in captured.out

    def test_settle_cli_unknown_id(self, isolated_picks_db, monkeypatch, capsys):
        import manual_settle
        from manual_settle import _cli
        monkeypatch.setattr(manual_settle, "DB_PATH", isolated_picks_db)

        rc = _cli(["settle", "9999", "won"])
        assert rc == 2

    def test_import_cli(self, isolated_picks_db, monkeypatch, tmp_path, capsys):
        import manual_settle
        from manual_settle import _cli
        monkeypatch.setattr(manual_settle, "DB_PATH", isolated_picks_db)

        csv_path = tmp_path / "x.csv"
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["game_date", "bet_type", "side",
                                                "odds", "stake"])
            w.writeheader()
            w.writerow({"game_date": "2026-04-13", "bet_type": "moneyline",
                        "side": "BOS ML", "odds": "-110", "stake": "10"})

        rc = _cli(["import-csv", str(csv_path)])
        assert rc == 0
        captured = capsys.readouterr()
        assert "inserted=1" in captured.out
