# Datasheet: Yola NLP Legacy (`yola1237` / retired ISO 639-3 `yol`)

## 1. Motivation & Scope
- **Purpose:** Reproducible, license-audited multi-layer historical corpus and tokenization benchmark for **Yola** (the extinct Middle-English-derived dialect of the Baronies of Forth and Bargy, County Wexford, Ireland), built on Disentangle Lab's `ainu-nlp-legacy` architecture.
- **Creator:** Maria Contreras / Disentangle Lab (2026).
- **Language Classification:** Indo-European → Germanic → West Germanic → Anglic (Middle English-derived). Glottocode: `yola1237`. ISO 639-3: `yol` (retired; merged into `enm`).

## 2. Composition & Five Immutable Layers
Every unit preserves five separate linguistic layers without overwriting diplomatic source text:
1. `text_original`: untouched diplomatic transcription from Poole (1867) or Vallancey (1788).
2. `text_translit`: cleaned NFC diplomatic form (typographic quotes and long-s `ſ` normalized, casing preserved).
3. `text_norm`: versioned Unicode NFC normalized surface form (`config/orthography_rules.v1.json`).
4. `morph_seg`: reserved for v0.2.0 morphological segmentation (`""` in v0.1.0, `boundary_gold_level="unsegmented"`).
5. `gloss`: English gloss / definition from the primary source (`translation_en` holds the full gloss/line translation; `etymology_note` preserves Barnes/Vallancey editorial notes).

## 3. Provenance & License Audit
Tracked in [`config/sources_catalog.json`](../config/sources_catalog.json) and enforced by `LicenseGate`:

| `source_id` | Citation | Period | Text License | Annotation License | Exported? |
|---|---|---|---|---|---|
| `poole_1867_glossary` | Jacob Poole (c. 1823–1827), ed. William Barnes (1867), *Glossary*, pp. 21–82 | 1823–1867 | Public Domain (1867) | CC-BY-4.0 | Yes |
| `poole_1867_verse` | Jacob Poole & William Barnes (ed.) (1867), *Songs, Metrical Pieces, Dialogue & 1836 Address*, pp. 83–118 | 1788–1867 | Public Domain (1867) | CC-BY-4.0 | Yes |
| `vallancey_1788_memoir` | Charles Vallancey (1788), *Transactions of the Royal Irish Academy* Vol. 2, pp. 19–41 | 1788 | Public Domain (1788) | CC-BY-4.0 | Yes |
| `dolan_omuirithe_1996` | T. P. Dolan & D. Ó Muirithe (1996), *The Dialect of Forth and Bargy* | 1996 | **IN COPYRIGHT** | All Rights Reserved | **Blocked** |

## 4. Known Limitations (v0.1.0)
- **OCR provenance:** Texts are extracted programmatically from Internet Archive DjVu OCR (`aglossarywithso00poolgoog`, `jstor-30079249`). Historical print artifacts (such as 1788 long-s `ſ` misread as `f` in Vallancey, or occasional dagger/letter OCR noise in Poole) are preserved faithfully in `text_original` and flagged via `confidence`.
- **Morphological segmentation:** Deferred to v0.2.0 (`morph_seg=""`). Consequently, the v0.1.0 tokenization probe reports Fertility, Tokens/Character, and held-out BPE compression without Morphological Boundary Accuracy (MBA).
