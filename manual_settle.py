"""
Manual settle / import for moneyball picks.

Two ways to use it:

1. **Settle a single pick by ID**:
       python -m moneyball.manual_settle settle <pick_id> won|lost|push [actual_payout]

2. **Bulk-import historical picks from a CSV**:
       python -m moneyball.manual_settle import-csv <path>

   CSV columns (header row required):
       game_date,bet_type,side,odds,units,unit_value,stake,
       potential_payout,risk_rating,edge_pct,confidence,
       result,actual_payout

   Missing optional columns are filled with sensible defaults so you can
   share a thin export from a spreadsheet without re-deriving every field.

The same primitives are exposed as Python functions (`settle_pick`,
`import_picks_csv`) so they can be called from a notebook or a Telegram
admin command later.
"""
from __future__ import annotations

import argparse
import csv
import os
import sqlite3
import sys
from datetime import date as _date
from typing import Iterable

sys.path.insert(0, os.path.dirname(__file__))
from config import DB_PATH

VALID_RESULTS = {"won", "lost", "push", "pending"}


def _open_db(db_path: str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path or DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ── Settle a single pick ─────────────────────────────────────────────────────


def settle_pick(pick_id: int, result: str, actual_payout: float | None = None,
                db_path: str | None = None) -> dict:
    """Mark a pick as settled. Returns the updated pick row.

    `actual_payout` is the gross payout (stake + profit on a win, 0 on a
    loss, stake refunded on a push). If omitted we infer:
        won  → potential_payout
        lost → 0
        push → stake
    """
    if result not in VALID_RESULTS:
        raise ValueError(f"result must be one of {sorted(VALID_RESULTS)}")

    conn = _open_db(db_path)
    row = conn.execute(
        "SELECT id, stake, potential_payout, result FROM picks WHERE id = ?",
        (pick_id,),
    ).fetchone()
    if not row:
        conn.close()
        raise ValueError(f"pick id {pick_id} not found")

    if actual_payout is None:
        if result == "won":
            actual_payout = row["potential_payout"]
        elif result == "push":
            actual_payout = row["stake"]
        else:
            actual_payout = 0.0

    conn.execute(
        """UPDATE picks
              SET result = ?, actual_payout = ?, settled_at = datetime('now')
            WHERE id = ?""",
        (result, actual_payout, pick_id),
    )
    conn.commit()
    updated = conn.execute(
        "SELECT * FROM picks WHERE id = ?", (pick_id,)
    ).fetchone()
    conn.close()
    return dict(updated)


# ── Bulk CSV import ──────────────────────────────────────────────────────────


_REQUIRED_COLUMNS = {"game_date", "bet_type", "side", "odds", "stake"}


def _coerce(row: dict) -> dict:
    """Fill in defaults and coerce types for a thin CSV row."""
    out = {
        "game_id":          int(row.get("game_id") or 0),
        "game_date":        row["game_date"].strip(),
        "bet_type":         row["bet_type"].strip(),
        "side":             row["side"].strip(),
        "odds":             int(row["odds"]),
        "units":            float(row.get("units") or 1.0),
        "unit_value":       float(row.get("unit_value") or 5.0),
        "stake":            float(row["stake"]),
        "potential_payout": float(row.get("potential_payout") or 0.0),
        "risk_rating":      int(row.get("risk_rating") or 3),
        "edge_pct":         float(row.get("edge_pct") or 0.0),
        "confidence":       int(row.get("confidence") or 0),
        "reasoning":        (row.get("reasoning") or "").strip(),
        "result":           (row.get("result") or "pending").strip(),
        "actual_payout":    float(row.get("actual_payout") or 0.0),
        "mode":             (row.get("mode") or "real").strip(),
    }
    if out["result"] not in VALID_RESULTS:
        raise ValueError(f"row {row}: result must be one of {sorted(VALID_RESULTS)}")
    return out


def import_picks_csv(path: str, db_path: str | None = None) -> dict:
    """Import a CSV of historical picks. Returns {inserted, skipped, errors}."""
    inserted = skipped = 0
    errors: list[str] = []

    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError("CSV has no header row")
        missing = _REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}")

        conn = _open_db(db_path)
        for i, row in enumerate(reader, start=2):  # 1 is header
            try:
                norm = _coerce(row)
            except Exception as exc:
                errors.append(f"line {i}: {exc}")
                skipped += 1
                continue

            try:
                conn.execute(
                    """INSERT INTO picks
                          (game_id, game_date, bet_type, side, odds, units,
                           unit_value, stake, potential_payout, risk_rating,
                           edge_pct, confidence, reasoning, result,
                           actual_payout, mode, settled_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                               CASE WHEN ? IN ('won','lost','push')
                                    THEN datetime('now') ELSE NULL END)""",
                    (norm["game_id"], norm["game_date"], norm["bet_type"],
                     norm["side"], norm["odds"], norm["units"],
                     norm["unit_value"], norm["stake"], norm["potential_payout"],
                     norm["risk_rating"], norm["edge_pct"], norm["confidence"],
                     norm["reasoning"], norm["result"], norm["actual_payout"],
                     norm["mode"], norm["result"]),
                )
                inserted += 1
            except Exception as exc:
                errors.append(f"line {i}: insert failed — {exc}")
                skipped += 1

        conn.commit()
        conn.close()

    return {"inserted": inserted, "skipped": skipped, "errors": errors}


# ── CLI ──────────────────────────────────────────────────────────────────────


def _cli(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Moneyball — manual settle / import",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("settle", help="Mark a single pick as won/lost/push")
    s.add_argument("pick_id", type=int)
    s.add_argument("result", choices=sorted(VALID_RESULTS))
    s.add_argument("actual_payout", type=float, nargs="?", default=None)

    i = sub.add_parser("import-csv", help="Bulk import historical picks from CSV")
    i.add_argument("path")

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.cmd == "settle":
        try:
            row = settle_pick(args.pick_id, args.result, args.actual_payout)
            print(f"settled pick {row['id']}: {row['side']} @ {row['odds']:+d} "
                  f"→ {row['result']}  payout=${row['actual_payout']:.2f}")
            return 0
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    elif args.cmd == "import-csv":
        try:
            result = import_picks_csv(args.path)
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"inserted={result['inserted']}  skipped={result['skipped']}")
        for err in result["errors"][:10]:
            print(f"  {err}", file=sys.stderr)
        if len(result["errors"]) > 10:
            print(f"  … and {len(result['errors']) - 10} more", file=sys.stderr)
        return 0 if result["inserted"] > 0 else 1
    return 1


if __name__ == "__main__":
    sys.exit(_cli())
