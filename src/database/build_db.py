"""Build the multi-layer Yola linguistic database (CSV, JSONL, SQLite) with deduplication.

Deduplication is performed strictly within `(dialect, doc_id, unit_type, text_norm)`
so cross-variety and cross-source attestations are preserved separately while exact
in-document duplicates are removed and logged.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Any

from src.connectors.base import LicenseGate, SourceConnector
from src.connectors.poole_1867_glossary import Poole1867GlossaryConnector
from src.connectors.poole_1867_verse import Poole1867VerseConnector
from src.connectors.vallancey_1788 import Vallancey1788Connector
from src.database.schema import CSV_COLUMNS, YolaUnit

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_DIR = REPO_ROOT / "data" / "database"
DB_CSV = DB_DIR / "yola_units.csv"
DB_JSONL = DB_DIR / "yola_units.jsonl"
DB_SQLITE = DB_DIR / "yola_corpus.sqlite"
DEDUP_REPORT = DB_DIR / "dedup_report.json"


def deduplicate_units(units: list[YolaUnit]) -> tuple[list[YolaUnit], dict[str, Any]]:
    """Remove exact duplicates within (dialect, doc_id, unit_type, text_norm) and report counts."""
    seen: set[tuple[str, str, str, str]] = set()
    kept: list[YolaUnit] = []
    dropped_by_source: dict[str, int] = {}

    for u in units:
        key = (u.dialect, u.doc_id, u.unit_type, u.text_norm)
        if key in seen:
            dropped_by_source[u.source_id] = dropped_by_source.get(u.source_id, 0) + 1
            continue
        seen.add(key)
        kept.append(u)

    report = {
        "input_units": len(units),
        "kept_units": len(kept),
        "duplicates_removed": len(units) - len(kept),
        "duplicates_removed_by_source": dropped_by_source,
    }
    return kept, report


def _write_sqlite(units: list[YolaUnit], sqlite_path: Path) -> None:
    if sqlite_path.exists():
        sqlite_path.unlink()
    conn = sqlite3.connect(sqlite_path)
    try:
        cols_sql = ", ".join(
            f"{c} INTEGER" if c == "line_num" else f"{c} TEXT"
            for c in CSV_COLUMNS
        )
        conn.execute(f"CREATE TABLE units ({cols_sql}, PRIMARY KEY (id))")
        placeholders = ", ".join(["?"] * len(CSV_COLUMNS))
        rows = [tuple(getattr(u, c) for c in CSV_COLUMNS) for u in units]
        conn.executemany(f"INSERT INTO units ({', '.join(CSV_COLUMNS)}) VALUES ({placeholders})", rows)
        conn.execute("CREATE INDEX idx_units_dialect ON units(dialect)")
        conn.execute("CREATE INDEX idx_units_doc ON units(doc_id)")
        conn.execute("CREATE INDEX idx_units_source ON units(source_id)")
        conn.commit()
    finally:
        conn.close()


def build_database(
    connectors: list[SourceConnector] | None = None,
    out_dir: Path = DB_DIR,
) -> dict[str, Any]:
    """Run all connectors, deduplicate, audit license status, and write CSV/JSONL/SQLite."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gate = LicenseGate()

    if connectors is None:
        connectors = [
            Poole1867GlossaryConnector(),
            Poole1867VerseConnector(),
            Vallancey1788Connector(),
        ]

    raw_units: list[YolaUnit] = []
    loaded_by_source: dict[str, int] = {}
    for conn in connectors:
        loaded = conn.load_units()
        loaded_by_source[conn.source_id] = len(loaded)
        raw_units.extend(loaded)

    deduped, dedup_report = deduplicate_units(raw_units)
    redistributable, blocked = gate.filter_redistributable(deduped)

    csv_path = out_dir / "yola_units.csv"
    jsonl_path = out_dir / "yola_units.jsonl"
    sqlite_path = out_dir / "yola_corpus.sqlite"
    report_path = out_dir / "dedup_report.json"

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for u in deduped:
            writer.writerow(u.model_dump())

    with jsonl_path.open("w", encoding="utf-8") as f:
        for u in deduped:
            f.write(json.dumps(u.model_dump(), ensure_ascii=False) + "\n")

    _write_sqlite(deduped, sqlite_path)

    summary = {
        "loaded_by_source": loaded_by_source,
        "deduplication": dedup_report,
        "redistributable_units": len(redistributable),
        "license_blocked_units_by_source": blocked,
    }
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    print(json.dumps(build_database(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
