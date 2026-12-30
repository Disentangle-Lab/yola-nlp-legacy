"""End-to-end verification tests for Yola NLP Legacy (yola1237 / yol)."""

from __future__ import annotations

import csv
import json
import sqlite3
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from src.connectors.base import LicenseGate
from src.connectors.poole_1867_glossary import Poole1867GlossaryConnector
from src.connectors.poole_1867_verse import Poole1867VerseConnector
from src.connectors.vallancey_1788 import Vallancey1788Connector
from src.database.build_db import build_database, deduplicate_units
from src.database.schema import YolaUnit
from src.dataset.build_cldf import build_cldf
from src.dataset.build_parquet import build_parquet
from src.evaluation.splits_and_stats import build_splits_and_stats
from src.evaluation.tokenization_probe import apply_bpe, train_bpe
from src.normalize.morphology import parse_morph_seg, segment_yola_word, verify_surface_alignment
from src.normalize.orthography import YolaOrthographyNormalizer

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_license_gate_blocks_copyrighted_and_allows_public_domain() -> None:
    gate = LicenseGate()
    assert gate.is_redistributable("poole_1867_glossary") is True
    assert gate.is_redistributable("poole_1867_verse") is True
    assert gate.is_redistributable("vallancey_1788_memoir") is True
    assert gate.is_redistributable("dolan_omuirithe_1996") is False

    with pytest.raises(KeyError):
        gate.get("unregistered_source_xyz")


def test_orthography_normalizer_preserves_original_and_applies_rules() -> None:
    norm = YolaOrthographyNormalizer()

    r1 = norm.normalize("*Abeit.", orthography_system="poole_1867_latin")
    assert r1.text_original == "*Abeit."
    assert r1.text_norm == "abeit"
    assert unicodedata.is_normalized("NFC", r1.text_norm)

    r2 = norm.normalize("ſtrong", orthography_system="vallancey_1788_latin")
    assert r2.text_original == "ſtrong"
    assert r2.text_translit == "strong"
    assert r2.text_norm == "strong"

    r3 = norm.normalize("Th’ weithest", orthography_system="poole_1867_latin")
    assert r3.text_original == "Th’ weithest"
    assert r3.text_norm == "th' weithest"

    r4 = norm.normalize("Baulk^s", orthography_system="poole_1867_latin")
    assert r4.text_original == "Baulk^s"
    assert r4.text_norm == "baulk's"

    r5 = norm.normalize("Hallee^", orthography_system="poole_1867_latin")
    assert r5.text_norm == "hallee"

    with pytest.raises(ValueError):
        norm.normalize("Yola", orthography_system="nonexistent_system")


def test_connectors_load_real_public_domain_sources() -> None:
    g_units = Poole1867GlossaryConnector().load_units()
    v_units = Poole1867VerseConnector().load_units()
    val_units = Vallancey1788Connector().load_units()

    assert len(g_units) >= 1000
    assert len(v_units) >= 150
    assert len(val_units) >= 200
    word_g = [u for u in g_units if u.unit_type == "word"][:50]
    assert all(verify_surface_alignment(u.text_norm, u.morph_seg) for u in word_g)


def test_yola_morphology_segmentation_and_boundaries() -> None:
    seg1, gl1 = segment_yola_word("zoween", "Sowing")
    assert seg1 == "zow-een" and gl1 == "full_gold"
    p1 = parse_morph_seg(seg1, gl1)
    assert p1.affix_boundaries == frozenset({3}) and p1.n_morphemes == 2

    seg2, gl2 = segment_yola_word("baulk's", "Unsawed timber")
    assert seg2 == "baulk='s" and gl2 == "partial_gold_clitic"
    p2 = parse_morph_seg(seg2, gl2)
    assert p2.clitic_boundaries == frozenset({5}) and p2.n_morphemes == 2

    seg3, gl3 = segment_yola_word("hindreth", "A hundred")
    assert seg3 == "hindreth" and gl3 == "full_gold"


def test_deduplication_preserves_cross_document_and_drops_in_doc_dups() -> None:
    u1 = YolaUnit(
        id="YOL-T-1",
        source_id="poole_1867_glossary",
        doc_id="doc_a",
        line_num=1,
        dialect="forth_and_bargy",
        period="1867",
        text_original="Aagar",
        text_translit="Aagar",
        text_norm="aagar",
        gloss="Eager",
    )
    u2 = u1.model_copy(update={"id": "YOL-T-2", "line_num": 2})
    u3 = u1.model_copy(update={"id": "YOL-T-3", "doc_id": "doc_b"})
    kept, report = deduplicate_units([u1, u2, u3])
    assert len(kept) == 2
    assert report["duplicates_removed"] == 1


def test_full_pipeline_outputs_and_zero_leakage(tmp_path: Path) -> None:
    db_dir = tmp_path / "db"
    summary = build_database(out_dir=db_dir)
    assert summary["redistributable_units"] > 1500
    assert summary["license_blocked_units_by_source"] == {}

    csv_path = db_dir / "yola_units.csv"
    sqlite_path = db_dir / "yola_corpus.sqlite"
    assert csv_path.exists()
    assert sqlite_path.exists()

    conn = sqlite3.connect(sqlite_path)
    try:
        n_sql = conn.execute("SELECT COUNT(*) FROM units").fetchone()[0]
    finally:
        conn.close()
    assert n_sql == summary["deduplication"]["kept_units"]

    stats_path = tmp_path / "corpus_stats.json"
    splits_path = tmp_path / "doc_splits.json"
    stats, splits = build_splits_and_stats(
        csv_path=csv_path,
        stats_out=stats_path,
        splits_out=splits_path,
    )
    assert stats["total_units"] == n_sql
    for d_name, d_payload in splits["dialects"].items():
        assert set(d_payload["train_doc_ids"]).isdisjoint(set(d_payload["test_doc_ids"])), f"Leak in {d_name}"

    cldf_dir = tmp_path / "cldf"
    cldf_res = build_cldf(csv_path=csv_path, out_dir=cldf_dir)
    assert cldf_res["exported_examples"] == n_sql
    assert (cldf_dir / "Generic-metadata.json").exists()
    assert (cldf_dir / "examples.csv").exists()

    hf_dir = tmp_path / "hf_repo"
    pq_res = build_parquet(csv_path=csv_path, splits_path=splits_path, out_dir=hf_dir)
    assert pq_res["text_train"] + pq_res["text_test"] == n_sql
    t_train = pq.read_table(hf_dir / "data" / "text" / "train.parquet")
    assert len(t_train) == pq_res["text_train"]


def test_bpe_training_and_application() -> None:
    merges = train_bpe(["zoween", "zoweare", "zpeen", "leigheen", "blayeen"], target_vocab_size=32)
    assert len(merges) > 0
    toks = apply_bpe("zoween", merges)
    assert "".join(toks) == "zoween"


def test_production_artifacts_exist() -> None:
    assert (REPO_ROOT / "data" / "database" / "yola_units.csv").exists()
    assert (REPO_ROOT / "data" / "database" / "yola_corpus.sqlite").exists()
    assert (REPO_ROOT / "data" / "processed" / "cldf" / "examples.csv").exists()
    assert (REPO_ROOT / "data" / "processed" / "hf_repo" / "data" / "text" / "train.parquet").exists()
    probe_json = REPO_ROOT / "data" / "processed" / "tokenization_probe.json"
    if probe_json.exists():
        data = json.loads(probe_json.read_text(encoding="utf-8"))
        assert data["audit"]["locked_unique_words"] > 1000
        assert "mba" in data["llm_tokenizers"]["o200k_base"]
    strat_json = REPO_ROOT / "data" / "processed" / "stratified_probe_v02.json"
    if strat_json.exists():
        sdata = json.loads(strat_json.read_text(encoding="utf-8"))
        assert "poole_1867_glossary" in sdata["sources"]
