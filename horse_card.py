"""
Moneyball — race-card persistence + ingestion CLI for horse handicapping.

Stores race entries in a horse_cards table inside the existing moneyball
SQLite DB. The table is keyed by a slug like 'kentucky-derby-2026' so a
single command can re-score the card on demand.

CLI:
    # Ingest from stdin or a path
    python -m moneyball.horse_card ingest <slug> [path-to-card.json]

    # Score (and pretty-print) a stored card
    python -m moneyball.horse_card score <slug>

    # List stored cards
    python -m moneyball.horse_card list

    # Delete a stored card
    python -m moneyball.horse_card delete <slug>

Card JSON shape (one race):
{
    "race_context": { ... see horses.py ... },
    "horses":       [ {...}, {...}, ... ]
}
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from typing import Iterable

sys.path.insert(0, os.path.dirname(__file__))
from config import DB_PATH
from horses import format_card, score_field


def _open_db(db_path: str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path or DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_table(conn: sqlite3.Connection):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS horse_cards (
            slug         TEXT PRIMARY KEY,
            race_context TEXT NOT NULL,
            horses_json  TEXT NOT NULL,
            updated_at   TEXT DEFAULT (datetime('now'))
        )
    """)
    conn.commit()


def save_card(slug: str, race_context: dict, horses: list[dict],
              db_path: str | None = None) -> None:
    """Upsert a race card by slug."""
    if not slug or not slug.replace("-", "").replace("_", "").isalnum():
        raise ValueError("slug must be alphanumeric (- and _ allowed)")
    if not isinstance(horses, list) or not horses:
        raise ValueError("horses must be a non-empty list")
    if not race_context:
        raise ValueError("race_context is required")

    conn = _open_db(db_path)
    _ensure_table(conn)
    conn.execute(
        """INSERT INTO horse_cards (slug, race_context, horses_json, updated_at)
           VALUES (?, ?, ?, datetime('now'))
           ON CONFLICT(slug) DO UPDATE SET
             race_context = excluded.race_context,
             horses_json  = excluded.horses_json,
             updated_at   = datetime('now')""",
        (slug, json.dumps(race_context), json.dumps(horses)),
    )
    conn.commit()
    conn.close()


def load_card(slug: str, db_path: str | None = None) -> dict | None:
    conn = _open_db(db_path)
    _ensure_table(conn)
    row = conn.execute(
        "SELECT race_context, horses_json, updated_at FROM horse_cards WHERE slug = ?",
        (slug,),
    ).fetchone()
    conn.close()
    if not row:
        return None
    return {
        "slug":         slug,
        "race_context": json.loads(row["race_context"]),
        "horses":       json.loads(row["horses_json"]),
        "updated_at":   row["updated_at"],
    }


def list_cards(db_path: str | None = None) -> list[dict]:
    conn = _open_db(db_path)
    _ensure_table(conn)
    rows = conn.execute(
        "SELECT slug, updated_at FROM horse_cards ORDER BY updated_at DESC"
    ).fetchall()
    conn.close()
    return [{"slug": r["slug"], "updated_at": r["updated_at"]} for r in rows]


def delete_card(slug: str, db_path: str | None = None) -> bool:
    conn = _open_db(db_path)
    _ensure_table(conn)
    cur = conn.execute("DELETE FROM horse_cards WHERE slug = ?", (slug,))
    conn.commit()
    conn.close()
    return cur.rowcount > 0


def score_saved_card(slug: str, db_path: str | None = None) -> dict | None:
    """Load + score. Returns None if the slug doesn't exist."""
    card = load_card(slug, db_path=db_path)
    if not card:
        return None
    field = score_field(card["horses"], card["race_context"])
    return {
        "slug":         slug,
        "race_context": card["race_context"],
        "scored":       field,
        "formatted":    format_card(field, card["race_context"]),
        "updated_at":   card["updated_at"],
    }


# ── CLI ──────────────────────────────────────────────────────────────────────


def _read_json(path_or_stdin: str | None) -> dict:
    if path_or_stdin and path_or_stdin != "-":
        with open(path_or_stdin) as fh:
            return json.load(fh)
    raw = sys.stdin.read()
    if not raw.strip():
        raise ValueError("no JSON on stdin")
    return json.loads(raw)


def _cli(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Moneyball — horse race cards")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Save (upsert) a race card")
    p_ing.add_argument("slug")
    p_ing.add_argument("path", nargs="?", default="-",
                       help="Path to card JSON, or '-' / omitted for stdin")

    p_sc = sub.add_parser("score", help="Score a saved race card")
    p_sc.add_argument("slug")

    sub.add_parser("list", help="List saved race cards")

    p_del = sub.add_parser("delete", help="Delete a saved race card")
    p_del.add_argument("slug")

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.cmd == "ingest":
        try:
            data = _read_json(args.path)
            save_card(args.slug, data["race_context"], data["horses"])
        except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"saved card: {args.slug}  ({len(data['horses'])} horses)")
        return 0

    if args.cmd == "score":
        result = score_saved_card(args.slug)
        if not result:
            print(f"error: no card found for slug '{args.slug}'", file=sys.stderr)
            return 2
        print(result["formatted"])
        return 0

    if args.cmd == "list":
        cards = list_cards()
        if not cards:
            print("(no cards stored)")
            return 0
        for c in cards:
            print(f"  {c['slug']:<40s}  updated {c['updated_at']}")
        return 0

    if args.cmd == "delete":
        if delete_card(args.slug):
            print(f"deleted: {args.slug}")
            return 0
        print(f"no card found for slug '{args.slug}'", file=sys.stderr)
        return 2

    return 1


if __name__ == "__main__":
    sys.exit(_cli())
