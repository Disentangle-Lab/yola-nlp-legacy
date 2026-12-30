"""Morphological Tokenization Probe for Yola (`yola1237` / `yol`) — v0.2.0.

Aligned with Disentangle Lab's 5-tokenizer cross-linguistic benchmark (Cholón, Sechura,
Mochica, Puquina, Ainu, Yola):
  1. Zero-shot LLM tokenizers (evaluated on locked exact-aligned unique Yola words):
       - `o200k_base` (tiktoken)
       - `cl100k_base` (tiktoken)
       - `xlm-roberta-base` (Hugging Face SentencePiece, leading `▁` excluded)
       - `google/mt5-base` (Hugging Face SentencePiece, leading `▁` excluded)
       - `Llamacha/pos_quechua` (Hugging Face Quechua tokenizer)
  2. Document-held-out statistical BPE sweep (V in {64, 128, 256, 512}):
       - Trained STRICTLY on `train_doc_ids` and evaluated STRICTLY on held-out
         `test_doc_ids` (asserted zero document overlap, zero leakage).

Metrics (95% bootstrap CIs, n_boot=2000, seed=42):
  - Fertility (tokens/word) & Tokens/character
  - Morphological Boundary Accuracy (MBA: micro Precision, Recall, F1)
  - Separate Recall for clitic ('=') vs. affix/compound ('-') boundaries
  - Matched-k Monte Carlo random-cut baseline + delta F1 over chance
  - Spearman rho(tokens, morphemes) & Partial Spearman rho(tokens, morphemes | char_len)
"""

from __future__ import annotations

import csv
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata, spearmanr

from src.connectors.base import LicenseGate
from src.normalize.morphology import parse_morph_seg, strip_boundary_markers, verify_surface_alignment

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_CSV = REPO_ROOT / "data" / "database" / "yola_units.csv"
SPLITS_JSON = REPO_ROOT / "data" / "processed" / "splits" / "doc_splits_by_dialect.json"
OUT_JSON = REPO_ROOT / "data" / "processed" / "tokenization_probe.json"

LLM_TOKENIZER_ORDER = [
    "o200k_base",
    "cl100k_base",
    "xlm-roberta-base",
    "google/mt5-base",
    "Llamacha/pos_quechua",
]


def audit_and_lock_words(
    csv_path: Path = DB_CSV,
    redistributable_only: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit single-word Yola units for exact NFC alignment and deduplicate by (dialect, surface)."""
    gate = LicenseGate()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    filtered = [r for r in rows if (not redistributable_only or gate.is_redistributable(r["source_id"]))]
    single_word = [r for r in filtered if r["unit_type"] == "word" and " " not in r["text_norm"].strip()]

    locked: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    excluded: list[dict[str, str]] = []
    dups = 0

    for r in single_word:
        norm = unicodedata.normalize("NFC", r["text_norm"].strip())
        mseg = unicodedata.normalize("NFC", r["morph_seg"].strip())
        if not mseg or not verify_surface_alignment(norm, mseg):
            excluded.append({"id": r["id"], "text_norm": norm, "morph_seg": mseg})
            continue
        surface = strip_boundary_markers(norm)
        if len(surface) < 2:
            continue
        key = (r["dialect"], surface)
        if key in seen:
            dups += 1
            continue
        seen.add(key)
        parsed = parse_morph_seg(mseg)
        locked.append(
            {
                "id": r["id"],
                "source_id": r["source_id"],
                "doc_id": r["doc_id"],
                "dialect": r["dialect"],
                "word": surface,
                "morph_seg": parsed.morph_seg,
                "segments": list(parsed.segments),
                "n_morphemes": parsed.n_morphemes,
                "gold_boundaries": set(parsed.all_boundaries),
                "clitic_boundaries": set(parsed.clitic_boundaries),
                "affix_boundaries": set(parsed.affix_boundaries),
            }
        )

    audit = {
        "single_word_rows_input": len(single_word),
        "locked_unique_words": len(locked),
        "polymorphemic_words": sum(1 for x in locked if x["n_morphemes"] >= 2),
        "monomorphemic_words": sum(1 for x in locked if x["n_morphemes"] == 1),
        "duplicates_dropped": dups,
        "excluded_unaligned": len(excluded),
    }
    return locked, audit


# ---------------------------------------------------------------------------
# Boundary Extractors (tiktoken, HF SentencePiece, BPE pieces)
# ---------------------------------------------------------------------------
def _tiktoken_char_boundaries(enc: Any, word: str) -> tuple[int, set[int], int]:
    tids = enc.encode(word)
    token_bytes = [enc.decode_single_token_bytes(tid) for tid in tids]
    char_end_byte: dict[int, int] = {}
    bpos = 0
    for idx, ch in enumerate(word, start=1):
        bpos += len(ch.encode("utf-8"))
        char_end_byte[bpos] = idx

    total_bytes = bpos
    bounds: set[int] = set()
    intra_char = 0
    cum = 0
    for tb in token_bytes[:-1]:
        cum += len(tb)
        if cum in char_end_byte:
            c_idx = char_end_byte[cum]
            if 0 < c_idx < len(word):
                bounds.add(c_idx)
        elif 0 < cum < total_bytes:
            intra_char += 1
    return len(tids), bounds, intra_char


def _hf_char_boundaries(tok: Any, word: str) -> tuple[int, set[int], int]:
    word_nfc = unicodedata.normalize("NFC", word)
    enc = tok(word_nfc, add_special_tokens=False, return_offsets_mapping=True)
    offsets: list[tuple[int, int]] = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
    tids = enc["input_ids"]
    pieces = tok.convert_ids_to_tokens(tids)

    bounds: set[int] = set()
    real_toks = 0
    for piece, (start, end) in zip(pieces, offsets, strict=True):
        if piece == "▁" or start == end:
            continue
        real_toks += 1
        if 0 < end < len(word_nfc):
            bounds.add(end)
    return max(1, real_toks), bounds, 0


def _boundaries_from_pieces(word: str, pieces: list[str]) -> tuple[int, set[int], int]:
    bounds: set[int] = set()
    pos = 0
    for p in pieces[:-1]:
        pos += len(p)
        if 0 < pos < len(word):
            bounds.add(pos)
    return max(1, len(pieces)), bounds, 0


# ---------------------------------------------------------------------------
# Minimal Leak-Free Character-Level BPE (trained strictly on train_doc_ids)
# ---------------------------------------------------------------------------
def train_bpe(train_words: list[str], target_vocab_size: int) -> list[tuple[str, str]]:
    vocab: Counter[tuple[str, ...]] = Counter()
    alphabet: set[str] = set()
    for w in train_words:
        chars = tuple(list(w) + ["</w>"])
        vocab[chars] += 1
        alphabet.update(chars)

    merges: list[tuple[str, str]] = []
    n_merges = max(0, target_vocab_size - len(alphabet))

    for _ in range(n_merges):
        pair_counts: Counter[tuple[str, str]] = Counter()
        for sym_seq, freq in vocab.items():
            for a, b in zip(sym_seq, sym_seq[1:]):
                pair_counts[(a, b)] += freq
        if not pair_counts:
            break
        best_pair, best_freq = pair_counts.most_common(1)[0]
        if best_freq < 2:
            break
        merges.append(best_pair)
        merged_sym = best_pair[0] + best_pair[1]
        new_vocab: Counter[tuple[str, ...]] = Counter()
        for sym_seq, freq in vocab.items():
            out: list[str] = []
            i = 0
            while i < len(sym_seq):
                if i < len(sym_seq) - 1 and sym_seq[i] == best_pair[0] and sym_seq[i + 1] == best_pair[1]:
                    out.append(merged_sym)
                    i += 2
                else:
                    out.append(sym_seq[i])
                    i += 1
            new_vocab[tuple(out)] += freq
        vocab = new_vocab

    return merges


def apply_bpe(word: str, merges: list[tuple[str, str]]) -> list[str]:
    syms = list(word) + ["</w>"]
    for a, b in merges:
        ab = a + b
        i = 0
        out: list[str] = []
        while i < len(syms):
            if i < len(syms) - 1 and syms[i] == a and syms[i + 1] == b:
                out.append(ab)
                i += 2
            else:
                out.append(syms[i])
                i += 1
        syms = out
    cleaned = [s.replace("</w>", "") for s in syms]
    return [s for s in cleaned if s] or [word]


# ---------------------------------------------------------------------------
# Bootstrap Metrics: Fertility, MBA, Matched-k Baseline, Spearman & Partial Spearman
# ---------------------------------------------------------------------------
def _bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "ci95": [0.0, 0.0]}
    mean = float(np.mean(values))
    if n == 1:
        return {"mean": round(mean, 4), "ci95": [round(mean, 4), round(mean, 4)]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    lo, hi = np.percentile(np.mean(values[idx], axis=1), [2.5, 97.5])
    return {"mean": round(mean, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def _partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    # Residualize rx and ry on rz
    slope_xz = np.cov(rx, rz)[0, 1] / max(1e-12, np.var(rz))
    slope_yz = np.cov(ry, rz)[0, 1] / max(1e-12, np.var(rz))
    res_x = rx - slope_xz * rz
    res_y = ry - slope_yz * rz
    if np.std(res_x) == 0 or np.std(res_y) == 0:
        return 0.0
    r = float(np.corrcoef(res_x, res_y)[0, 1])
    return round(r, 4)


def _matched_random_baseline(
    items: list[dict[str, Any]],
    pred_k: list[int],
    n_trials: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    """Monte Carlo matched-k random-cut baseline over polymorphemic + monomorphemic items."""
    rng = random.Random(seed)
    f1s: list[float] = []
    for _ in range(n_trials):
        tp = pred_tot = gold_tot = 0
        for item, k in zip(items, pred_k, strict=True):
            wlen = len(item["word"])
            gold = item["gold_boundaries"]
            gold_tot += len(gold)
            possible = list(range(1, wlen))
            kk = min(k, len(possible))
            if kk > 0:
                rand_b = set(rng.sample(possible, kk))
                pred_tot += kk
                tp += len(rand_b & gold)
        p = tp / pred_tot if pred_tot else 0.0
        r = tp / gold_tot if gold_tot else 0.0
        f1s.append((2 * p * r / (p + r)) if (p + r) else 0.0)
    return {"random_f1_mean": round(float(np.mean(f1s)), 4)}


def evaluate_predictions(
    items: list[dict[str, Any]],
    preds: list[tuple[int, set[int], int]],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    toks = np.array([p[0] for p in preds], dtype=float)
    chars = np.array([max(1, len(it["word"])) for it in items], dtype=float)
    morphs = np.array([it["n_morphemes"] for it in items], dtype=float)
    tpc = toks / chars
    single_tok = (toks == 1).astype(float)

    tp_arr = np.array([len(p[1] & it["gold_boundaries"]) for it, p in zip(items, preds, strict=True)], dtype=float)
    pred_arr = np.array([len(p[1]) for p in preds], dtype=float)
    gold_arr = np.array([len(it["gold_boundaries"]) for it in items], dtype=float)
    clitic_tp = sum(len(p[1] & it["clitic_boundaries"]) for it, p in zip(items, preds, strict=True))
    clitic_tot = sum(len(it["clitic_boundaries"]) for it in items)
    affix_tp = sum(len(p[1] & it["affix_boundaries"]) for it, p in zip(items, preds, strict=True))
    affix_tot = sum(len(it["affix_boundaries"]) for it in items)

    tp_sum, pred_sum, gold_sum = float(tp_arr.sum()), float(pred_arr.sum()), float(gold_arr.sum())
    prec = tp_sum / pred_sum if pred_sum else 0.0
    rec = tp_sum / gold_sum if gold_sum else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    # Bootstrap CI for micro MBA F1
    rng = np.random.default_rng(seed)
    n = len(items)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_tp = tp_arr[idx].sum(axis=1)
    b_pr = pred_arr[idx].sum(axis=1)
    b_go = gold_arr[idx].sum(axis=1)
    b_p = np.divide(b_tp, b_pr, out=np.zeros_like(b_tp), where=b_pr > 0)
    b_r = np.divide(b_tp, b_go, out=np.zeros_like(b_tp), where=b_go > 0)
    b_f1 = np.divide(2 * b_p * b_r, b_p + b_r, out=np.zeros_like(b_tp), where=(b_p + b_r) > 0)
    f1_lo, f1_hi = np.percentile(b_f1, [2.5, 97.5])

    rand_base = _matched_random_baseline(items, [len(p[1]) for p in preds], seed=seed)
    rho_raw = float(spearmanr(toks, morphs).statistic) if (np.std(toks) > 0 and np.std(morphs) > 0) else 0.0
    rho_part = _partial_spearman(toks, morphs, chars)

    return {
        "n_words": len(items),
        "fertility": _bootstrap_ci(toks, n_boot=n_boot, seed=seed),
        "tokens_per_char": _bootstrap_ci(tpc, n_boot=n_boot, seed=seed),
        "single_token_rate": _bootstrap_ci(single_tok, n_boot=n_boot, seed=seed),
        "mba": {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "f1_ci95": [round(float(f1_lo), 4), round(float(f1_hi), 4)],
            "clitic_recall": round(clitic_tp / clitic_tot, 4) if clitic_tot else 0.0,
            "affix_recall": round(affix_tp / affix_tot, 4) if affix_tot else 0.0,
            "matched_random_f1": rand_base["random_f1_mean"],
            "delta_f1_over_random": round(f1 - rand_base["random_f1_mean"], 4),
            "tp": int(tp_sum),
            "pred_boundaries": int(pred_sum),
            "gold_boundaries": int(gold_sum),
        },
        "spearman_tokens_vs_morphemes": round(rho_raw, 4),
        "partial_spearman_given_charlen": rho_part,
        "intra_char_utf8_splits": int(sum(p[2] for p in preds)),
    }


def _run_llm_preds(name: str, items: list[dict[str, Any]]) -> list[tuple[int, set[int], int]]:
    if name in ("o200k_base", "cl100k_base"):
        import tiktoken

        enc = tiktoken.get_encoding(name)
        return [_tiktoken_char_boundaries(enc, it["word"]) for it in items]

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    return [_hf_char_boundaries(tok, it["word"]) for it in items]


def run_probe(
    csv_path: Path = DB_CSV,
    splits_path: Path = SPLITS_JSON,
    out_path: Path = OUT_JSON,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the 5-tokenizer LLM MBA probe + held-out BPE sweep and write JSON report."""
    locked, audit = audit_and_lock_words(csv_path, redistributable_only=True)

    llm_results: dict[str, Any] = {}
    for name in LLM_TOKENIZER_ORDER:
        preds = _run_llm_preds(name, locked)
        llm_results[name] = evaluate_predictions(locked, preds, n_boot=n_boot, seed=seed)

    # Document-held-out BPE sweep on `forth_and_bargy`
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    fb = splits["dialects"]["forth_and_bargy"]
    assert set(fb["train_doc_ids"]).isdisjoint(set(fb["test_doc_ids"])), "Document leakage detected!"

    train_words = [
        strip_boundary_markers(u["text_norm"].strip())
        for u in fb["train_units"]
        if u["unit_type"] == "word" and " " not in u["text_norm"].strip() and len(strip_boundary_markers(u["text_norm"].strip())) >= 2
    ]

    test_items: list[dict[str, Any]] = []
    seen_test: set[str] = set()
    for u in fb["test_units"]:
        if u["unit_type"] != "word" or " " in u["text_norm"].strip():
            continue
        mseg = u["morph_seg"].strip()
        if not mseg or not verify_surface_alignment(u["text_norm"], mseg):
            continue
        surface = strip_boundary_markers(u["text_norm"].strip())
        if len(surface) < 2 or surface in seen_test:
            continue
        seen_test.add(surface)
        parsed = parse_morph_seg(mseg)
        test_items.append(
            {
                "id": u["id"],
                "word": surface,
                "n_morphemes": parsed.n_morphemes,
                "gold_boundaries": set(parsed.all_boundaries),
                "clitic_boundaries": set(parsed.clitic_boundaries),
                "affix_boundaries": set(parsed.affix_boundaries),
            }
        )

    bpe_sweep: dict[str, Any] = {}
    for v_size in (64, 128, 256, 512):
        merges = train_bpe(train_words, target_vocab_size=v_size)
        preds = [_boundaries_from_pieces(it["word"], apply_bpe(it["word"], merges)) for it in test_items]
        res = evaluate_predictions(test_items, preds, n_boot=n_boot, seed=seed)
        res["merges_learned"] = len(merges)
        bpe_sweep[f"bpe_V{v_size}"] = res

    payload = {
        "language": "Yola (yola1237 / yol)",
        "corpus_version": "0.2.0",
        "morph_seg_provenance": "gloss-conditioned rule-verified silver/semi-gold (src/normalize/morphology.py)",
        "audit": audit,
        "heldout_bpe_train_words": len(train_words),
        "heldout_bpe_test_unique_words": len(test_items),
        "bootstrap_config": {"n_boot": n_boot, "seed": seed, "ci_level": 0.95},
        "llm_tokenizers": llm_results,
        "heldout_bpe_sweep": bpe_sweep,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    print(json.dumps(run_probe(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
