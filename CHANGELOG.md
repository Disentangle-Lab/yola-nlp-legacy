# Changelog

## [0.2.0] - 2026-12-30
### Added
- Gloss-conditioned Yola morphological segmentation module (`src/normalize/morphology.py`) preserving typed clitic (`=`) and affix/compound (`-`) boundaries with 100% NFC surface alignment (`1,631 / 1,631` exact match, 0 mismatches).
- Full Morphological Boundary Accuracy (MBA: Precision, Recall, F1, separate Clitic `=` and Affix `-` Recall), matched-k Monte Carlo random-cut baseline ($\Delta F_1$), and Spearman / Partial Spearman $\rho$ in `src/evaluation/tokenization_probe.py`.
- Source- and morpheme-count-stratified probe (`src/evaluation/stratified_probe.py`) with paired bootstrap $\Delta\text{MBA-F1}$ comparisons across all 5 Disentangle Lab benchmark tokenizers.
- Deterministic DjVu OCR caret cleanup (`orthography_rules.v1.json` v1.1.0), parallel verse continuation merging, GitHub Actions CI (`.github/workflows/ci.yml`), and Zenodo metadata (`.zenodo.json`).

## [0.1.0] - 2026-12-30
### Added
- Reproducible 5-layer computational linguistics pipeline for **Yola** (`yola1237` / retired ISO 639-3 `yol`), adapted from `ainu-nlp-legacy` under **Apache License 2.0**.
- Public Domain primary source connectors:
  - `poole_1867_glossary`: Jacob Poole (collected c. 1823–1827), ed. William Barnes (1867), Glossary (pp. 21–82).
  - `poole_1867_verse`: Poole/Barnes (1867) Songs, Metrical Pieces, Dialogue & 1836 Congratulatory Address to Earl Mulgrave (pp. 83–118).
  - `vallancey_1788_memoir`: Charles Vallancey (1788), *Memoir* Vocabulary and *A Yola Zong* (*Trans. Royal Irish Academy*, Vol. 2).
- `LicenseGate` provenance enforcement blocking copyrighted modern editions (`dolan_omuirithe_1996`).
- Versioned Unicode NFC orthography normalizer (`config/orthography_rules.v1.json`).
- Variety-isolated, document-grouped train/test splits and overlap audit (`src/evaluation/splits_and_stats.py`).
- CLDF v1.0 (`data/processed/cldf/`) and license-separated Parquet/JSONL (`data/processed/hf_repo/`) publishers.
- Cross-linguistic 5-tokenizer fertility & held-out BPE probe (`src/evaluation/tokenization_probe.py`) and `pytest` verification suite.
