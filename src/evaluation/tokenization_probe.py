"""Cross-Linguistic 5-Tokenizer Probe & Held-Out BPE Sweep for Yola (`yola1237` / `yol`).

Aligned with Disentangle Lab's 5-tokenizer cross-linguistic benchmark (Cholón, Sechura,
Mochica, Puquina, Ainu, Yola) for direct comparability:
  1. Zero-shot LLM tokenizers (evaluated on full locked unique Yola word types):
       - `o200k_base` (tiktoken)
       - `cl100k_base` (tiktoken)
       - `xlm-roberta-base` (Hugging Face SentencePiece, leading `▁` excluded)
       - `google/mt5-base` (Hugging Face SentencePiece, leading `▁` excluded)
       - `Llamacha/pos_quechua` (Hugging Face Quechua tokenizer)
  2. Document-held-out statistical BPE sweep (V in {64, 128, 256, 512}):
       - Trained STRICTLY on `train_doc_ids` and evaluated STRICTLY on held-out
         `test_doc_ids` (asserted zero document overlap, zero leakage).

Metrics (95% bootstrap CIs, n_boot=2000, seed=42):
  - Fertility (mean tokens / word)
  - Tokens / character (compression ratio)
  - Single-token word rate (% of Yola words kept intact as 1 token)

Note: In v0.1.0, `morph_seg` is intentionally deferred to v0.2.0, so Morphological
Boundary Accuracy (MBA) is marked `deferred_to_v0.2.0`.
"""

from __future__ import annotations

import csv
import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from src.connectors.base import LicenseGate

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


def load_unique_yola_words(csv_path: Path = DB_CSV, redistributable_only: bool = True) -> list[str]:
    """Load deduplicated NFC single-word Yola surface forms."""
    gate = LicenseGate()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    seen: set[str] = set()
    words: list[str] = []
    for r in rows:
        if redistributable_only and not gate.is_redistributable(r["source_id"]):
            continue
        if r["unit_type"] != "word":
            continue
        w = unicodedata.normalize("NFC", r["text_norm"].strip())
        if not w or " " in w or len(w) < 2:
            continue
        if w not in seen:
            seen.add(w)
            words.append(w)
    return sorted(words)


def _bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    mean = float(np.mean(values))
    if n <= 1:
        return mean, mean, mean
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(values[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return round(mean, 4), round(float(lo), 4), round(float(hi), 4)


def _score_token_counts(words: list[str], token_counts: list[int], n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    toks = np.array(token_counts, dtype=float)
    chars = np.array([max(1, len(w)) for w in words], dtype=float)
    tpc = toks / chars
    single_tok = (toks == 1).astype(float)

    fert_m, fert_lo, fert_hi = _bootstrap_ci(toks, n_boot=n_boot, seed=seed)
    tpc_m, tpc_lo, tpc_hi = _bootstrap_ci(tpc, n_boot=n_boot, seed=seed)
    st_m, st_lo, st_hi = _bootstrap_ci(single_tok, n_boot=n_boot, seed=seed)

    return {
        "n_words": len(words),
        "fertility": {"mean": fert_m, "ci95": [fert_lo, fert_hi]},
        "tokens_per_char": {"mean": tpc_m, "ci95": [tpc_lo, tpc_hi]},
        "single_token_rate": {"mean": st_m, "ci95": [st_lo, st_hi]},
        "total_tokens": int(np.sum(toks)),
        "total_chars": int(np.sum(chars)),
    }


def _tokenize_with_llm(name: str, words: list[str]) -> list[int]:
    if name in ("o200k_base", "cl100k_base"):
        import tiktoken

        enc = tiktoken.get_encoding(name)
        return [max(1, len(enc.encode(w))) for w in words]

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    counts: list[int] = []
    for w in words:
        pieces = tok.tokenize(w)
        # Strip standalone SentencePiece leading underscore token if emitted separately
        cleaned = [p for p in pieces if p != "▁"]
        counts.append(max(1, len(cleaned)))
    return counts


# ---------------------------------------------------------------------------
# Minimal Leak-Free Character-Level BPE (trained strictly on train_doc_ids)
# ---------------------------------------------------------------------------
def train_bpe(train_words: list[str], target_vocab_size: int) -> list[tuple[str, str]]:
    """Train simple character-level BPE merges strictly on `train_words`."""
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


def run_probe(
    csv_path: Path = DB_CSV,
    splits_path: Path = SPLITS_JSON,
    out_path: Path = OUT_JSON,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the 5-tokenizer LLM probe + held-out BPE sweep and write JSON report."""
    all_words = load_unique_yola_words(csv_path, redistributable_only=True)

    llm_results: dict[str, Any] = {}
    for name in LLM_TOKENIZER_ORDER:
        try:
            counts = _tokenize_with_llm(name, all_words)
            llm_results[name] = _score_token_counts(all_words, counts, n_boot=n_boot, seed=seed)
        except Exception as exc:  # pragma: no cover
            llm_results[name] = {"error": str(exc)}

    # Held-out document-level BPE sweep on `forth_and_bargy` word splits
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    fb = splits["dialects"]["forth_and_bargy"]
    assert set(fb["train_doc_ids"]).isdisjoint(set(fb["test_doc_ids"])), "Document leakage detected!"

    train_words = [
        unicodedata.normalize("NFC", u["text_norm"].strip())
        for u in fb["train_units"]
        if u["unit_type"] == "word" and " " not in u["text_norm"].strip() and len(u["text_norm"].strip()) >= 2
    ]
    test_words = sorted(
        {
            unicodedata.normalize("NFC", u["text_norm"].strip())
            for u in fb["test_units"]
            if u["unit_type"] == "word" and " " not in u["text_norm"].strip() and len(u["text_norm"].strip()) >= 2
        }
    )

    bpe_sweep: dict[str, Any] = {}
    for v_size in (64, 128, 256, 512):
        merges = train_bpe(train_words, target_vocab_size=v_size)
        counts = [len(apply_bpe(w, merges)) for w in test_words]
        res = _score_token_counts(test_words, counts, n_boot=n_boot, seed=seed)
        res["merges_learned"] = len(merges)
        bpe_sweep[f"bpe_V{v_size}"] = res

    payload = {
        "language": "Yola (yola1237 / yol)",
        "corpus_version": "0.1.0",
        "mba_status": "deferred_to_v0.2.0 (morph_seg not yet annotated in v0.1.0)",
        "full_word_eval_count": len(all_words),
        "heldout_bpe_train_words": len(train_words),
        "heldout_bpe_test_unique_words": len(test_words),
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
