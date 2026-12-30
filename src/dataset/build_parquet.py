"""Build license-separated Parquet + JSONL + Dataset Card bundle for Yola NLP Legacy.

Follows Disentangle Lab's Layer License Separation convention (`ainu-nlp-legacy`):
  - Config `text`        (Public Domain primary texts + CC-BY-4.0 curation):
      unit_id, source_id, doc_id, line_num, dialect, period, script_original,
      text_original, text_translit, text_norm, translation_en, etymology_note,
      unit_type, confidence, rules_version, text_license
  - Config `annotations` (CC-BY-4.0 Disentangle Lab annotations):
      unit_id, source_id, dialect, morph_seg, gloss, gloss_status,
      boundary_gold_level, annotation_license
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from src.connectors.base import LicenseGate

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_CSV = REPO_ROOT / "data" / "database" / "yola_units.csv"
SPLITS_JSON = REPO_ROOT / "data" / "processed" / "splits" / "doc_splits_by_dialect.json"
STATS_JSON = REPO_ROOT / "data" / "processed" / "corpus_stats.json"
DATASHEET_SRC = REPO_ROOT / "docs" / "DATASHEET.md"
CHANGELOG_SRC = REPO_ROOT / "CHANGELOG.md"
HF_DIR = REPO_ROOT / "data" / "processed" / "hf_repo"


def _to_text_row(r: dict[str, Any], gate: LicenseGate) -> dict[str, Any]:
    smeta = gate.get(r["source_id"])
    return {
        "unit_id": r["id"],
        "source_id": r["source_id"],
        "doc_id": r["doc_id"],
        "line_num": int(r["line_num"]),
        "dialect": r["dialect"],
        "period": r["period"],
        "script_original": r["script_original"],
        "text_original": r["text_original"],
        "text_translit": r["text_translit"],
        "text_norm": r["text_norm"],
        "translation_en": r["translation_en"],
        "etymology_note": r["etymology_note"],
        "unit_type": r["unit_type"],
        "confidence": r["confidence"],
        "rules_version": r["rules_version"],
        "text_license": smeta.text_license,
    }


def _to_annotation_row(r: dict[str, Any], gate: LicenseGate) -> dict[str, Any]:
    smeta = gate.get(r["source_id"])
    return {
        "unit_id": r["id"],
        "source_id": r["source_id"],
        "dialect": r["dialect"],
        "morph_seg": r["morph_seg"],
        "gloss": r["gloss"],
        "gloss_status": r["gloss_status"],
        "boundary_gold_level": r["boundary_gold_level"],
        "annotation_license": smeta.annotation_license,
    }


def _write_parquet_and_jsonl(rows: list[dict[str, Any]], parquet_path: Path, jsonl_path: Path) -> None:
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, parquet_path)
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_hf_readme(hf_dir: Path, n_total: int, n_train: int, n_test: int, dialects: list[str]) -> None:
    card = f"""---
license: cc-by-4.0
task_categories:
  - text-generation
  - translation
language:
  - enm
tags:
  - yola
  - forth-and-bargy
  - historical-linguistics
  - extinct-languages
  - low-resource-nlp
  - cldf
  - disentangle-lab
pretty_name: Yola NLP Legacy (Forth and Bargy, Wexford) — v0.1.0
configs:
  - config_name: text
    data_files:
      - split: train
        path: data/text/train.parquet
      - split: test
        path: data/text/test.parquet
  - config_name: annotations
    data_files:
      - split: train
        path: data/annotations/train.parquet
      - split: test
        path: data/annotations/test.parquet
---

# Yola NLP Legacy (`yola1237` / retired ISO 639-3 `yol`) — v0.1.0

Multi-layer historical linguistic corpus for **Yola** (the extinct Middle-English-derived dialect of the Baronies of Forth and Bargy, County Wexford, Ireland), built with Disentangle Lab's reproducible `*-nlp-legacy` architecture.

- **Total license-verified units:** {n_total} (`train`: {n_train}, `test`: {n_test})
- **Varieties:** {", ".join(dialects)}
- **Primary Public Domain sources:**
  1. Jacob Poole (collected c. 1823–1827), ed. William Barnes (1867). *A Glossary, with some pieces of verse, of the old dialect of the English colony in the baronies of Forth and Bargy, county of Wexford, Ireland*. London: J. Russell Smith.
  2. Charles Vallancey (1788). *Memoir of the Language, Manners, and Customs of an Anglo-Saxon Colony Settled in the Baronies of Forth and Bargie...*. *Transactions of the Royal Irish Academy*, Vol. 2, pp. 19–41.
- **Code License:** Apache-2.0
- **Data / Annotation License:** Public Domain primary texts; CC-BY-4.0 Disentangle Lab curation and schema.
"""
    (hf_dir / "README.md").write_text(card, encoding="utf-8")


def build_parquet(
    csv_path: Path = DB_CSV,
    splits_path: Path = SPLITS_JSON,
    out_dir: Path = HF_DIR,
) -> dict[str, Any]:
    """Export license-verified train/test Parquet + JSONL configs and Dataset Card."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gate = LicenseGate()

    splits_data = json.loads(splits_path.read_text(encoding="utf-8"))
    train_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    dialects: list[str] = []

    for d_name, d_payload in sorted(splits_data["dialects"].items()):
        dialects.append(d_name)
        for r in d_payload["train_units"]:
            if gate.is_redistributable(r["source_id"]):
                train_rows.append(r)
        for r in d_payload["test_units"]:
            if gate.is_redistributable(r["source_id"]):
                test_rows.append(r)

    text_train = [_to_text_row(r, gate) for r in train_rows]
    text_test = [_to_text_row(r, gate) for r in test_rows]
    ann_train = [_to_annotation_row(r, gate) for r in train_rows]
    ann_test = [_to_annotation_row(r, gate) for r in test_rows]

    _write_parquet_and_jsonl(text_train, out_dir / "data" / "text" / "train.parquet", out_dir / "data" / "text" / "train.jsonl")
    _write_parquet_and_jsonl(text_test, out_dir / "data" / "text" / "test.parquet", out_dir / "data" / "text" / "test.jsonl")
    _write_parquet_and_jsonl(ann_train, out_dir / "data" / "annotations" / "train.parquet", out_dir / "data" / "annotations" / "train.jsonl")
    _write_parquet_and_jsonl(ann_test, out_dir / "data" / "annotations" / "test.parquet", out_dir / "data" / "annotations" / "test.jsonl")

    _write_hf_readme(out_dir, len(train_rows) + len(test_rows), len(train_rows), len(test_rows), dialects)
    if DATASHEET_SRC.exists():
        shutil.copy2(DATASHEET_SRC, out_dir / "DATASHEET.md")
    if CHANGELOG_SRC.exists():
        shutil.copy2(CHANGELOG_SRC, out_dir / "CHANGELOG.md")

    return {
        "out_dir": str(out_dir),
        "text_train": len(text_train),
        "text_test": len(text_test),
        "annotations_train": len(ann_train),
        "annotations_test": len(ann_test),
        "dialects": dialects,
    }


def main() -> None:
    print(json.dumps(build_parquet(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
