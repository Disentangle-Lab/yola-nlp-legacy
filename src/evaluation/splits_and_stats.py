"""Variety-isolated, source-stratified document-level splits and overlap audit for Yola.

Anti-leakage guarantees:
  1. Splits are ALWAYS grouped by `doc_id` (never by line/entry).
  2. Varieties (`forth_and_bargy`, `forth`, `bargy`) are NEVER mixed inside a single split.
  3. Within each variety, documents are stratified by `source_id`.
  4. Explicitly audits exact `text_norm` overlap between `train` and `test`.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.connectors.base import LicenseGate

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_CSV = REPO_ROOT / "data" / "database" / "yola_units.csv"
STATS_JSON = REPO_ROOT / "data" / "processed" / "corpus_stats.json"
SPLITS_JSON = REPO_ROOT / "data" / "processed" / "splits" / "doc_splits_by_dialect.json"


def _load_units(csv_path: Path, redistributable_only: bool = True) -> list[dict[str, Any]]:
    gate = LicenseGate()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out: list[dict[str, Any]] = []
    for r in rows:
        if redistributable_only and not gate.is_redistributable(r["source_id"]):
            continue
        r["line_num"] = int(r["line_num"])
        out.append(r)
    return out


def build_splits_and_stats(
    csv_path: Path = DB_CSV,
    seed: int = 42,
    test_doc_ratio: float = 0.25,
    redistributable_only: bool = True,
    stats_out: Path = STATS_JSON,
    splits_out: Path = SPLITS_JSON,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute corpus statistics, source-stratified document splits per variety, and overlap audits."""
    rows = _load_units(csv_path, redistributable_only=redistributable_only)

    by_dialect: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_dialect[r["dialect"]].append(r)
        by_source[r["source_id"]].append(r)

    word_rows = [r for r in rows if r["unit_type"] == "word" and " " not in r["text_norm"]]
    rng = random.Random(seed)
    dialect_splits: dict[str, Any] = {}
    dialect_stats: dict[str, Any] = {}

    for dialect in sorted(by_dialect):
        d_rows = by_dialect[dialect]
        docs_by_source: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for r in d_rows:
            docs_by_source[r["source_id"]][r["doc_id"]].append(r)

        train_docs: list[str] = []
        test_docs: list[str] = []
        all_docs_map: dict[str, list[dict[str, Any]]] = {}

        for sid in sorted(docs_by_source):
            s_docs = docs_by_source[sid]
            for did, items in s_docs.items():
                all_docs_map[did] = items
            doc_ids = sorted(s_docs.keys())
            rng.shuffle(doc_ids)

            if len(doc_ids) == 1:
                train_docs.extend(doc_ids)
            else:
                n_test = max(1, round(len(doc_ids) * test_doc_ratio))
                if n_test >= len(doc_ids):
                    n_test = len(doc_ids) - 1
                test_docs.extend(doc_ids[:n_test])
                train_docs.extend(doc_ids[n_test:])

        train_docs = sorted(train_docs)
        test_docs = sorted(test_docs)
        train_rows = [r for did in train_docs for r in all_docs_map[did]]
        test_rows = [r for did in test_docs for r in all_docs_map[did]]

        assert set(train_docs).isdisjoint(set(test_docs)), f"Document leakage in dialect {dialect}!"
        assert all(r["dialect"] == dialect for r in train_rows + test_rows), f"Dialect mixing in {dialect}!"

        train_word_types = {r["text_norm"] for r in train_rows if r["unit_type"] == "word"}
        test_word_types = {r["text_norm"] for r in test_rows if r["unit_type"] == "word"}
        overlap_types = sorted(train_word_types & test_word_types)
        unseen_test_types = sorted(test_word_types - train_word_types)

        dialect_splits[dialect] = {
            "dialect": dialect,
            "train_doc_ids": train_docs,
            "test_doc_ids": test_docs,
            "train_count": len(train_rows),
            "test_count": len(test_rows),
            "cross_split_word_overlap": {
                "train_unique_word_types": len(train_word_types),
                "test_unique_word_types": len(test_word_types),
                "exact_overlap_types": len(overlap_types),
                "unseen_test_word_types": len(unseen_test_types),
                "overlap_rate_of_test": round(len(overlap_types) / max(1, len(test_word_types)), 4),
            },
            "train_units": train_rows,
            "test_units": test_rows,
        }

        word_types = {r["text_norm"] for r in d_rows if r["unit_type"] == "word"}
        unit_types = dict(Counter(r["unit_type"] for r in d_rows))
        sources_in_d = dict(Counter(r["source_id"] for r in d_rows))
        dialect_stats[dialect] = {
            "units": len(d_rows),
            "documents": len(all_docs_map),
            "unique_word_types": len(word_types),
            "unit_types": unit_types,
            "sources": sources_in_d,
            "train_docs": len(train_docs),
            "test_docs": len(test_docs),
            "cross_split_word_overlap": dialect_splits[dialect]["cross_split_word_overlap"],
        }

    stats = {
        "corpus_version": "0.1.0",
        "language": "Yola (yola1237 / yol)",
        "redistributable_only": redistributable_only,
        "total_units": len(rows),
        "total_documents": len({r["doc_id"] for r in rows}),
        "total_dialects": len(by_dialect),
        "single_word_units": len(word_rows),
        "unique_word_types_total": len({r["text_norm"] for r in word_rows}),
        "units_by_source": {sid: len(lst) for sid, lst in sorted(by_source.items())},
        "units_by_type": dict(Counter(r["unit_type"] for r in rows)),
        "dialects": dialect_stats,
        "morph_seg_status": "deferred_to_v0.2.0 (v0.1.0 focuses on NFC orthography normalization and English glosses)",
    }

    splits_payload = {
        "split_protocol": "document_grouped_stratified_by_source_and_dialect",
        "seed": seed,
        "test_doc_ratio": test_doc_ratio,
        "dialects": dialect_splits,
    }

    stats_out.parent.mkdir(parents=True, exist_ok=True)
    splits_out.parent.mkdir(parents=True, exist_ok=True)
    stats_out.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    splits_out.write_text(json.dumps(splits_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stats, splits_payload


def main() -> None:
    stats, _ = build_splits_and_stats()
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
