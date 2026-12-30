# Yola NLP Legacy (`yola1237` / `yol`) — v0.1.0

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

Reproducible computational linguistics pipeline for **Yola** (the extinct Middle-English-derived dialect of the Baronies of Forth and Bargy, County Wexford, Ireland; Glottocode: `yola1237`, retired ISO 639-3: `yol`), reusing Disentangle Lab's `ainu-nlp-legacy` architecture.

## Core Design Principles

1. **Five Immutable Linguistic Layers:** `text_original` → `text_translit` → `text_norm` → `morph_seg` → `gloss`. `text_original` is never overwritten. (In v0.1.0, `morph_seg` is reserved for v0.2.0.)
2. **Primary Public Domain Sources:**
   - **Jacob Poole (1867), ed. William Barnes:** *A Glossary, with some pieces of verse, of the old dialect of the English colony in the baronies of Forth and Bargy, county of Wexford, Ireland* (Glossary pp. 21–82 + 10 parallel Forth/English verse, dialogue & 1836 Address pieces pp. 83–118).
   - **Charles Vallancey (1788):** *Memoir of the Language, Manners, and Customs of an Anglo-Saxon Colony Settled in the Baronies of Forth and Bargie...* (*Transactions of the Royal Irish Academy*, Vol. 2, pp. 19–41: Vocabulary + *A Yola Zong*).
3. **Unicode NFC & Versioned Rules:** All normalization rules are versioned in [`config/orthography_rules.v1.json`](config/orthography_rules.v1.json).
4. **Document-Level, Variety-Isolated Splits:** Deduplicates within `(dialect, doc_id, unit_type, text_norm)` and splits strictly by `doc_id` per variety (`forth_and_bargy`, `forth`, `bargy`) with zero document leakage.
5. **License-Gated CLDF + Parquet Publication:** Separates original text license from annotation license in [`config/sources_catalog.json`](config/sources_catalog.json) and [`docs/DATASHEET.md`](docs/DATASHEET.md). Copyrighted modern editions (e.g., Dolan & Ó Muirithe 1996) are blocked by `LicenseGate`.
6. **Cross-Linguistic 5-Tokenizer Probe (`src/evaluation/tokenization_probe.py`):** Evaluates `o200k_base`, `cl100k_base`, `xlm-roberta-base`, `google/mt5-base`, and `Llamacha/pos_quechua` plus document-held-out BPE ($V \in \{64, 128, 256, 512\}$) on Fertility and Tokens/Character with 95% bootstrap CIs.

## Quickstart

```bash
python -m src.database.build_db
python -m src.evaluation.splits_and_stats
python -m src.dataset.build_cldf
python -m src.dataset.build_parquet
python -m src.evaluation.tokenization_probe
pytest
```

## License

- **Code, pipeline, normalizer, and Disentangle Lab curation:** **Apache License 2.0** ([`LICENSE`](LICENSE)).
- **Primary corpus texts:** Public Domain (1788, 1867); tracked per-source in [`config/sources_catalog.json`](config/sources_catalog.json) and [`docs/DATASHEET.md`](docs/DATASHEET.md).
