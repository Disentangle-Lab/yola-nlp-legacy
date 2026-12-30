"""Pydantic v2 schema for the Yola (Forth & Bargy) multi-layer linguistic database.

Enforces 5 separate, immutable linguistic layers (never overwriting `text_original`),
matching Disentangle Lab's cross-linguistic pipeline architecture (`ainu-nlp-legacy`,
`cholon-nlp-legacy`, `mochica-nlp-legacy`, `puquina-nlp-legacy`):
  1. `text_original`  — untouched diplomatic text from primary source (Poole 1867 / Vallancey 1788)
  2. `text_translit`  — cleaned NFC diplomatic form (editorial markers/whitespace cleaned, case preserved)
  3. `text_norm`      — versioned normalized surface form (NFC, lowercase, rules in orthography_rules.v1.json)
  4. `morph_seg`      — reserved for v0.2.0 morpheme segmentation (empty in v0.1.0)
  5. `gloss`          — English gloss / definition from primary source
"""

from __future__ import annotations

import unicodedata
from typing import Literal

from pydantic import BaseModel, Field, field_validator

DialectId = Literal["forth_and_bargy", "forth", "bargy", "unknown"]
ScriptType = Literal["latin"]
UnitType = Literal["word", "phrase", "sentence", "verse_line"]
GlossStatus = Literal["attested", "analysis", "unverified"]
BoundaryGoldLevel = Literal["full_gold", "partial_gold_clitic", "unsegmented"]
ConfidenceLevel = Literal["high", "medium", "low"]


class YolaUnit(BaseModel):
    """A single traceable multi-layer Yola linguistic unit."""

    id: str = Field(..., min_length=1, description="Unique stable unit ID, e.g., YOL-POOLE1867-GLOS-0001")
    source_id: str = Field(..., min_length=1, description="Source ID from config/sources_catalog.json")
    doc_id: str = Field(..., min_length=1, description="Document/letter-section/poem ID for leak-free splits")
    line_num: int = Field(..., ge=1, description="1-based entry or line index inside doc_id")
    dialect: DialectId = Field(..., description="Barony/variety tag (forth_and_bargy | forth | bargy | unknown)")
    period: str = Field(..., min_length=1, description="Attestation year or period, e.g., '1823-1867', '1788'")
    script_original: ScriptType = Field(default="latin", description="Script of text_original")

    # 5 immutable linguistic layers
    text_original: str = Field(..., min_length=1, description="Layer 1: Untouched diplomatic text from source")
    text_translit: str = Field(..., min_length=1, description="Layer 2: Cleaned NFC diplomatic form")
    text_norm: str = Field(..., min_length=1, description="Layer 3: Versioned normalized surface form (NFC)")
    morph_seg: str = Field(default="", description="Layer 4: Morpheme segmentation (reserved for v0.2.0)")
    gloss: str = Field(default="", description="Layer 5: English gloss or definition from primary source")

    gloss_status: GlossStatus = Field(default="attested")
    boundary_gold_level: BoundaryGoldLevel = Field(default="unsegmented")
    translation_en: str = Field(default="", description="English translation / full gloss")
    etymology_note: str = Field(default="", description="Editorial etymology or comparative note from Barnes/Vallancey")
    unit_type: UnitType = Field(default="word")
    confidence: ConfidenceLevel = Field(default="high")
    rules_version: str = Field(default="1.0.0", description="orthography_rules version applied to text_norm")

    @field_validator("text_original", "text_translit", "text_norm", "source_id", "doc_id")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Field must be non-empty")
        return s

    @field_validator("text_translit", "text_norm", "morph_seg")
    @classmethod
    def _enforce_nfc(cls, v: str) -> str:
        return unicodedata.normalize("NFC", v.strip())


CSV_COLUMNS: list[str] = [
    "id",
    "source_id",
    "doc_id",
    "line_num",
    "dialect",
    "period",
    "script_original",
    "text_original",
    "text_translit",
    "text_norm",
    "morph_seg",
    "gloss",
    "gloss_status",
    "boundary_gold_level",
    "translation_en",
    "etymology_note",
    "unit_type",
    "confidence",
    "rules_version",
]
