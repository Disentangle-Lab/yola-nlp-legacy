---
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

- **Total license-verified units:** 1888 (`train`: 1513, `test`: 375)
- **Varieties:** bargy, forth, forth_and_bargy
- **Primary Public Domain sources:**
  1. Jacob Poole (collected c. 1823–1827), ed. William Barnes (1867). *A Glossary, with some pieces of verse, of the old dialect of the English colony in the baronies of Forth and Bargy, county of Wexford, Ireland*. London: J. Russell Smith.
  2. Charles Vallancey (1788). *Memoir of the Language, Manners, and Customs of an Anglo-Saxon Colony Settled in the Baronies of Forth and Bargie...*. *Transactions of the Royal Irish Academy*, Vol. 2, pp. 19–41.
- **Code License:** Apache-2.0
- **Data / Annotation License:** Public Domain primary texts; CC-BY-4.0 Disentangle Lab curation and schema.
