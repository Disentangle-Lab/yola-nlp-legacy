"""Stratified Morphological Tokenization Probe for Yola v0.2.0.

Mirrors Disentangle Lab's `ainu-nlp-legacy/src/evaluation/stratified_probe.py`:
  1. Stratified by primary source (reported separately, no amalgamated global figure):
       - `poole_1867_glossary`  (1823-1867, 25 alphabetical sections)
       - `vallancey_1788_memoir` (1788, 16 alphabetical sections)
  2. Stratified by morpheme count:
       - `monomorphemic` (`n_morphemes == 1`): fertility, tokens/char, over-segmentation rate
       - `polymorphemic` (`n_morphemes >= 2`): MBA-P/R/F1, Clitic(=)R, Affix(-)R, ΔF1 vs random
  3. Paired bootstrap differences (ΔMBA-F1, 95% CI) to substantiate tokenizer rankings
     across all 5 Disentangle Lab benchmark tokenizers.
"""

from __future__ import annotations

import csv
import json
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.connectors.base import LicenseGate
from src.evaluation.tokenization_probe import (
    LLM_TOKENIZER_ORDER,
    _hf_char_boundaries,
    _tiktoken_char_boundaries,
    evaluate_predictions,
)
from src.normalize.morphology import parse_morph_seg, strip_boundary_markers, verify_surface_alignment

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_CSV = REPO_ROOT / "data" / "database" / "yola_units.csv"
OUT_JSON = REPO_ROOT / "data" / "processed" / "stratified_probe_v02.json"

PAIRED_SPECS = [
    ("o200k_minus_cl100k", "o200k_base", "cl100k_base"),
    ("o200k_minus_xlmr", "o200k_base", "xlm-roberta-base"),
    ("o200k_minus_mt5", "o200k_base", "google/mt5-base"),
    ("mt5_minus_xlmr", "google/mt5-base", "xlm-roberta-base"),
    ("o200k_minus_quberta", "o200k_base", "Llamacha/pos_quechua"),
]


def load_typed_word_items(csv_path: Path = DB_CSV) -> list[dict[str, Any]]:
    gate = LicenseGate()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    items: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for r in rows:
        if not gate.is_redistributable(r["source_id"]):
            continue
        if r["unit_type"] != "word" or " " in r["text_norm"].strip():
            continue
        norm = unicodedata.normalize("NFC", r["text_norm"].strip())
        mseg = unicodedata.normalize("NFC", r["morph_seg"].strip())
        if not mseg or not verify_surface_alignment(norm, mseg):
            continue
        surface = strip_boundary_markers(norm)
        if len(surface) < 2:
            continue
        key = (r["source_id"], r["dialect"], surface)
        if key in seen:
            continue
        seen.add(key)
        parsed = parse_morph_seg(mseg)
        items.append(
            {
                "id": r["id"],
                "source_id": r["source_id"],
                "doc_id": r["doc_id"],
                "dialect": r["dialect"],
                "word": surface,
                "morph_seg": parsed.morph_seg,
                "n_morphemes": parsed.n_morphemes,
                "is_polymorphemic": parsed.n_morphemes >= 2,
                "gold_boundaries": set(parsed.all_boundaries),
                "clitic_boundaries": set(parsed.clitic_boundaries),
                "affix_boundaries": set(parsed.affix_boundaries),
            }
        )
    return items


def _paired_bootstrap_delta_f1(
    items: list[dict[str, Any]],
    preds_a: list[tuple[int, set[int], int]],
    preds_b: list[tuple[int, set[int], int]],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"delta_f1": 0.0, "ci95": [0.0, 0.0], "significant_95": False}

    tp_a = np.array([len(p[1] & it["gold_boundaries"]) for it, p in zip(items, preds_a, strict=True)], dtype=float)
    pr_a = np.array([len(p[1]) for p in preds_a], dtype=float)
    tp_b = np.array([len(p[1] & it["gold_boundaries"]) for it, p in zip(items, preds_b, strict=True)], dtype=float)
    pr_b = np.array([len(p[1]) for p in preds_b], dtype=float)
    go = np.array([len(it["gold_boundaries"]) for it in items], dtype=float)

    def _f1(tp: np.ndarray, pr: np.ndarray, g: np.ndarray) -> np.ndarray:
        p = np.divide(tp, pr, out=np.zeros_like(tp), where=pr > 0)
        r = np.divide(tp, g, out=np.zeros_like(tp), where=g > 0)
        return np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)

    obs_delta = float(_f1(tp_a.sum(), pr_a.sum(), go.sum()) - _f1(tp_b.sum(), pr_b.sum(), go.sum()))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_delta = _f1(tp_a[idx].sum(axis=1), pr_a[idx].sum(axis=1), go[idx].sum(axis=1)) - _f1(
        tp_b[idx].sum(axis=1), pr_b[idx].sum(axis=1), go[idx].sum(axis=1)
    )
    lo, hi = np.percentile(b_delta, [2.5, 97.5])
    sig = bool(lo > 0 or hi < 0)
    return {
        "delta_f1": round(obs_delta, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "significant_95": sig,
    }


def run_stratified_probe(
    csv_path: Path = DB_CSV,
    out_path: Path = OUT_JSON,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    import tiktoken
    from transformers import AutoTokenizer

    items = load_typed_word_items(csv_path)
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_source[it["source_id"]].append(it)

    # Load all 5 tokenizers once
    tok_objs: dict[str, Any] = {}
    for name in LLM_TOKENIZER_ORDER:
        if name in ("o200k_base", "cl100k_base"):
            tok_objs[name] = ("tiktoken", tiktoken.get_encoding(name))
        else:
            tok_objs[name] = ("hf", AutoTokenizer.from_pretrained(name))

    def _predict_all(sub_items: list[dict[str, Any]]) -> dict[str, list[tuple[int, set[int], int]]]:
        out: dict[str, list[tuple[int, set[int], int]]] = {}
        for name in LLM_TOKENIZER_ORDER:
            kind, obj = tok_objs[name]
            if kind == "tiktoken":
                out[name] = [_tiktoken_char_boundaries(obj, it["word"]) for it in sub_items]
            else:
                out[name] = [_hf_char_boundaries(obj, it["word"]) for it in sub_items]
        return out

    sources_report: dict[str, Any] = {}
    for sid in sorted(by_source):
        s_items = by_source[sid]
        mono_items = [it for it in s_items if not it["is_polymorphemic"]]
        poly_items = [it for it in s_items if it["is_polymorphemic"]]

        mono_preds = _predict_all(mono_items)
        poly_preds = _predict_all(poly_items)

        mono_metrics: dict[str, Any] = {}
        poly_metrics: dict[str, Any] = {}
        for name in LLM_TOKENIZER_ORDER:
            if mono_items:
                m_res = evaluate_predictions(mono_items, mono_preds[name], n_boot=n_boot, seed=seed)
                overseg = float(np.mean([1.0 if p[0] > 1 else 0.0 for p in mono_preds[name]]))
                mono_metrics[name] = {
                    "n_words": len(mono_items),
                    "fertility": m_res["fertility"],
                    "tokens_per_char": m_res["tokens_per_char"],
                    "over_segmentation_rate": round(overseg, 4),
                }
            if poly_items:
                poly_metrics[name] = evaluate_predictions(poly_items, poly_preds[name], n_boot=n_boot, seed=seed)

        paired_diffs: dict[str, Any] = {}
        if poly_items:
            for label, tok_a, tok_b in PAIRED_SPECS:
                paired_diffs[label] = _paired_bootstrap_delta_f1(
                    poly_items, poly_preds[tok_a], poly_preds[tok_b], n_boot=n_boot, seed=seed
                )

        sources_report[sid] = {
            "n_total": len(s_items),
            "n_monomorphemic": len(mono_items),
            "n_polymorphemic": len(poly_items),
            "n_documents": len({it["doc_id"] for it in s_items}),
            "monomorphemic": mono_metrics,
            "polymorphemic": poly_metrics,
            "paired_bootstrap_delta_f1_polymorphemic": paired_diffs,
        }

    payload = {
        "language": "Yola (yola1237 / yol)",
        "corpus_version": "0.2.0",
        "bootstrap_config": {"n_boot": n_boot, "seed": seed, "ci_level": 0.95},
        "sources": sources_report,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    print(json.dumps(run_stratified_probe(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
