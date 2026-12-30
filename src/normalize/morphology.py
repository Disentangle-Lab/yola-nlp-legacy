"""Yola (Forth & Bargy) morphological boundary policy, parser, and gloss-conditioned segmenter.

Aligned with Disentangle Lab's typed boundary schema (`ainu-nlp-legacy`):
  - '=' clitic boundaries (proclitics: w'=, ch'=, th'=, t'=, f'=; enclitics: ='s, ='t)
  - '-' affix / derivational / compound boundaries (ee-, miz-, -een, -eare, -agh, -eth, -zil, -es, -en, -ly, compounds)

Both '=' and '-' are preserved in `morph_seg` as typed boundaries, while
`strip_boundary_markers()` verifies exact NFC surface alignment against `text_norm`.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

BoundaryType = Literal["clitic", "affix"]
GoldLevel = Literal["full_gold", "partial_gold_clitic", "unsegmented"]


@dataclass(frozen=True)
class MorphSegmentation:
    """Parsed morphological segmentation of a single Yola word."""

    morph_seg: str
    surface: str
    segments: tuple[str, ...]
    clitic_boundaries: frozenset[int]
    affix_boundaries: frozenset[int]
    all_boundaries: frozenset[int]
    boundary_types: dict[int, BoundaryType]
    n_morphemes: int
    gold_level: GoldLevel


def strip_boundary_markers(text: str) -> str:
    """Remove '=' and '-' boundary markers while preserving Unicode NFC."""
    return unicodedata.normalize("NFC", text).replace("=", "").replace("-", "")


def parse_morph_seg(morph_seg: str, explicit_gold_level: GoldLevel | None = None) -> MorphSegmentation:
    """Parse a single-word Yola `morph_seg` string preserving typed '=' and '-' boundaries."""
    seg_nfc = unicodedata.normalize("NFC", morph_seg.strip())
    if not seg_nfc:
        return MorphSegmentation(
            morph_seg="",
            surface="",
            segments=(),
            clitic_boundaries=frozenset(),
            affix_boundaries=frozenset(),
            all_boundaries=frozenset(),
            boundary_types={},
            n_morphemes=0,
            gold_level=explicit_gold_level or "unsegmented",
        )

    segments: list[str] = []
    buf: list[str] = []
    clitic_b: set[int] = set()
    affix_b: set[int] = set()
    b_types: dict[int, BoundaryType] = {}
    char_pos = 0

    for ch in seg_nfc:
        if ch in ("=", "-"):
            if buf:
                segments.append("".join(buf))
                buf = []
            if char_pos > 0:
                if ch == "=":
                    clitic_b.add(char_pos)
                    b_types[char_pos] = "clitic"
                else:
                    affix_b.add(char_pos)
                    b_types[char_pos] = "affix"
        else:
            buf.append(ch)
            char_pos += 1

    if buf:
        segments.append("".join(buf))

    surface = "".join(segments)
    all_b = frozenset(clitic_b | affix_b)

    if explicit_gold_level is not None:
        glevel: GoldLevel = explicit_gold_level
    elif clitic_b and not affix_b:
        glevel = "partial_gold_clitic"
    else:
        glevel = "full_gold"

    return MorphSegmentation(
        morph_seg=seg_nfc,
        surface=surface,
        segments=tuple(segments),
        clitic_boundaries=frozenset(clitic_b),
        affix_boundaries=frozenset(affix_b),
        all_boundaries=all_b,
        boundary_types=b_types,
        n_morphemes=len(segments),
        gold_level=glevel,
    )


def verify_surface_alignment(text_norm: str, morph_seg: str) -> bool:
    """Return True iff `morph_seg` without '=' and '-' equals `text_norm` without '=' and '-' (both NFC)."""
    norm_surface = strip_boundary_markers(text_norm.strip())
    seg_surface = strip_boundary_markers(morph_seg.strip())
    return bool(norm_surface) and (seg_surface == norm_surface)


# ---------------------------------------------------------------------------
# Conservative Gloss-Conditioned Yola Morphological Analyzer (v0.2.0)
# ---------------------------------------------------------------------------
_PROCLITIC_RE = re.compile(r"^(w'|ch'|th'|t'|f'|d'|y'|a')([a-z]{1,})$")
_ENCLITIC_RE = re.compile(r"^([a-z]{2,})('s|'t|'m|'ll|'d)$")
_ING_GLOSS_RE = re.compile(r"\b[a-z]{3,}ing\b", re.IGNORECASE)
_AGENT_GLOSS_RE = re.compile(r"\b(?:a\s+)?[a-z]{3,}(?:er|or)\b|one who\b", re.IGNORECASE)
_PLURAL_GLOSS_RE = re.compile(r"\b[a-z]{3,}(?:s|es|en)\b", re.IGNORECASE)
_ADV_GLOSS_RE = re.compile(r"\b[a-z]{3,}ly\b", re.IGNORECASE)
_PAST_GLOSS_RE = re.compile(r"\b(?:to\s+[a-z]+|[a-z]{3,}ed|grieve|go)\b", re.IGNORECASE)


def segment_yola_word(text_norm: str, gloss: str = "") -> tuple[str, GoldLevel]:
    """Produce a conservative, gloss-conditioned morphological segmentation for a single Yola word.

    Returns ``(morph_seg, boundary_gold_level)`` guaranteed to satisfy
    ``verify_surface_alignment(text_norm, morph_seg)``.
    """
    w = unicodedata.normalize("NFC", text_norm.strip())
    g = gloss.strip()
    if not w or " " in w:
        return "", "unsegmented"

    # Strip stray trailing hyphen OCR edge cases cleanly (leave unsegmented if malformed)
    if w.startswith("-") or w.endswith("-"):
        return w.strip("-") or "", "unsegmented"

    # 1. Existing hyphenated forms: Yola past participle `ee-` or explicit compounds (`bumble-bee`)
    if "-" in w:
        parts = [p for p in w.split("-") if p]
        if len(parts) >= 2:
            return "-".join(parts), "full_gold"

    # 2. Clitics with apostrophe (`=`): proclitics (w'=had, f'=ad) and enclitics (baulk='s, bilo='t)
    m_enc = _ENCLITIC_RE.match(w)
    if m_enc:
        stem, clitic = m_enc.group(1), m_enc.group(2)
        return f"{stem}={clitic}", "partial_gold_clitic"

    m_pro = _PROCLITIC_RE.match(w)
    if m_pro:
        clitic, stem = m_pro.group(1), m_pro.group(2)
        return f"{clitic}={stem}", "partial_gold_clitic"

    # 3. Productive prefixes (`-`)
    prefix = ""
    stem = w
    if (stem.startswith("miz") or stem.startswith("mis")) and len(stem) >= 6 and stem not in {"mistrace", "mistem"}:
        prefix = stem[:3] + "-"
        stem = stem[3:]
    elif stem.startswith("un") and len(stem) >= 5 and any(k in g.lower() for k in ("not ", "shy", "strange", "un")):
        prefix = "un-"
        stem = stem[2:]

    # 4. Productive suffixes (`-`), gloss-conditioned to avoid false splits
    suffix = ""
    if (stem.endswith("zill") and len(stem) >= 6) or (stem.endswith("zil") and len(stem) >= 5):
        suf_len = 4 if stem.endswith("zill") else 3
        if "self" in g.lower() or "selves" in g.lower():
            suffix = "-" + stem[-suf_len:]
            stem = stem[:-suf_len]
    elif stem.endswith("eens") and len(stem) >= 6 and _ING_GLOSS_RE.search(g):
        suffix = "-een-s"
        stem = stem[:-4]
    elif stem.endswith("een") and len(stem) >= 5 and (
        _ING_GLOSS_RE.search(g) or "teen" in g.lower() or "little" in g.lower() or "small" in g.lower()
    ):
        suffix = "-een"
        stem = stem[:-3]
    elif stem.endswith("eare") and len(stem) >= 6 and _AGENT_GLOSS_RE.search(g):
        suffix = "-eare"
        stem = stem[:-4]
    elif stem.endswith("ere") and len(stem) >= 6 and _AGENT_GLOSS_RE.search(g) and "quarter" not in g.lower():
        suffix = "-ere"
        stem = stem[:-3]
    elif (stem.endswith("augh") and len(stem) >= 6) or (stem.endswith("agh") and len(stem) >= 5):
        suf_len = 4 if stem.endswith("augh") else 3
        if stem[:-suf_len] not in {"dho", "la", "ca"}:
            suffix = "-" + stem[-suf_len:]
            stem = stem[:-suf_len]
    elif stem.endswith("eth") and len(stem) >= 5 and _PAST_GLOSS_RE.search(g) and "hundred" not in g.lower():
        suffix = "-eth"
        stem = stem[:-3]
    elif stem.endswith("ly") and len(stem) >= 5 and (_ADV_GLOSS_RE.search(g) or "mostly" in g.lower()):
        suffix = "-ly"
        stem = stem[:-2]
    elif stem.endswith("es") and len(stem) >= 5 and stem not in {"deenees", "alomes"} and _PLURAL_GLOSS_RE.search(g) and not g.lower().startswith("a "):
        suffix = "-es"
        stem = stem[:-2]
    elif stem.endswith("en") and not stem.endswith("een") and len(stem) >= 5 and (
        "ashes" in g.lower() or "plural" in g.lower() or g.lower().endswith("s")
    ):
        suffix = "-en"
        stem = stem[:-2]

    seg = f"{prefix}{stem}{suffix}"
    assert verify_surface_alignment(w, seg), f"Alignment mismatch: {w!r} vs {seg!r}"
    return seg, "full_gold"
