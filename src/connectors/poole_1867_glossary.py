"""Connector for Jacob Poole (1867), edited by William Barnes — Glossary (pp. 21-82).

Primary source:
  Poole, Jacob (collected c. 1823-1827), ed. William Barnes (1867).
  A Glossary, with some pieces of verse, of the old dialect of the English
  colony in the baronies of Forth and Bargy, county of Wexford, Ireland.
  London: J. Russell Smith. (Public Domain; Internet Archive: aglossarywithso00poolgoog)

Parses the alphabetical Glossary section (lines ~1006-4065) into validated
5-layer YolaUnit records grouped by alphabetical section (`poole_1867_glossary_<LETTER>`).
"""

from __future__ import annotations

import re
from pathlib import Path

from src.connectors.base import LicenseGate
from src.database.schema import DialectId, UnitType, YolaUnit
from src.normalize.morphology import segment_yola_word
from src.normalize.orthography import YolaOrthographyNormalizer

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_PATH = REPO_ROOT / "data" / "raw" / "poole_1867" / "poole_1867_djvu.txt"

# Running page headers in Barnes (1867) DjVu OCR
_HEADER_RE = re.compile(
    r"^(?:\d{1,3}|[OC]\d|l\d)?\s*"
    r"(?:G?L?O?S?S?A?R?[YT]|6L0SSABT|OLOSSABT|GLOSSABT|OF\s+F[O0]RTH|OP\s+F[O0]RTH)",
    re.IGNORECASE,
)
_PAGE_ONLY_RE = re.compile(r"^\d{1,3}\s*$")

# Glossary headword line: starts with optional editorial marker (*, ♦, †, ‡, [, or OCR t/f before uppercase)
# followed by a capitalized word (or short phrase), optional comma-separated variants, then '.' or multiple spaces
_ENTRY_START_RE = re.compile(
    r"^(?P<marker>[*♦†‡^]|[tf](?=[A-Z]))?"
    r"(?P<head>\[?[A-Z][A-Za-z'\-\^]{0,28}(?:,\s*(?:[*♦†‡]|[tf](?=[A-Z]))?[A-Z][A-Za-z'\-\^]{1,28}){0,4}\]?)"
    r"(?:\.|\s{2,})"
    r"\s*(?P<body>.*)$"
)

# Bracketed Barnes editorial / etymological notes
_BRACKET_NOTE_RE = re.compile(r"\[([^\[\]]{2,})\]")


def _is_running_header(line: str) -> bool:
    s = line.strip()
    if not s or _PAGE_ONLY_RE.match(s):
        return True
    upper = s.upper()
    if len(s) < 65 and (
        "GLOSSARY" in upper
        or "GLOSSABT" in upper
        or "OLOSSABT" in upper
        or "6L0SSABT" in upper
        or ("FORTH" in upper and ("BARGY" in upper or "BABGY" in upper or "BARGT" in upper or "BABOY" in upper))
    ):
        # Make sure it's not a real glossary entry mentioning Forth & Bargy
        if not re.match(r"^[A-Z][a-z]+\.", s):
            return True
    return False


def _detect_dialect(full_text: str) -> DialectId:
    lower = full_text.lower()
    has_bargy = "bargy" in lower or "tomhaggard" in lower
    has_forth = "barony of forth" in lower or "in forth" in lower
    if has_bargy and not has_forth:
        return "bargy"
    if has_forth and not has_bargy:
        return "forth"
    return "forth_and_bargy"


def _clean_headword(raw_hw: str) -> str:
    hw = raw_hw.strip()
    # Strip OCR-misread dagger (leading t or f immediately before uppercase letter)
    hw = re.sub(r"^[tf](?=[A-Z])", "", hw)
    hw = re.sub(r"^[*♦†‡^]+\s*", "", hw)
    hw = hw.strip("[] .,;:")
    return hw


def _extract_gloss_and_etym(body: str) -> tuple[str, str]:
    body_clean = body.lstrip("] ")
    notes = _BRACKET_NOTE_RE.findall(body_clean)
    etym = "; ".join(re.sub(r"\s+", " ", n).strip() for n in notes)
    gloss_clean = _BRACKET_NOTE_RE.sub(" ", body_clean)
    gloss_clean = re.sub(r"\s+", " ", gloss_clean).strip(" .;:")
    if not gloss_clean and etym:
        gloss_clean = etym
    return gloss_clean, etym


class Poole1867GlossaryConnector:
    """Parse Jacob Poole's 1867 Yola Glossary into 5-layer YolaUnit records."""

    source_id: str = "poole_1867_glossary"

    def __init__(
        self,
        raw_path: Path = DEFAULT_RAW_PATH,
        normalizer: YolaOrthographyNormalizer | None = None,
    ) -> None:
        self.raw_path = raw_path
        self.normalizer = normalizer or YolaOrthographyNormalizer()
        self.gate = LicenseGate()
        self.meta = self.gate.get(self.source_id)

    def load_units(self) -> list[YolaUnit]:
        if not self.raw_path.exists():
            return []

        lines = self.raw_path.read_text(encoding="utf-8", errors="replace").splitlines()

        # Locate glossary start (after "Holinshed's Chronicle.") and end (before "SONGS, METEICAL PIECES")
        start_idx = 0
        end_idx = len(lines)
        for i, ln in enumerate(lines):
            if "Holinshed" in ln and i > 900:
                start_idx = i + 1
                break
        for i in range(start_idx, len(lines)):
            u = lines[i].strip().upper()
            if u.startswith("SONGS,") and "PIECES" in u:
                end_idx = i
                break

        # Collect raw entries (headword_block, body_text)
        raw_entries: list[tuple[str, str]] = []
        cur_head: str | None = None
        cur_body_parts: list[str] = []
        current_letter = "A"
        pending_letter: str | None = None
        pending_count = 0

        for ln in lines[start_idx:end_idx]:
            s = ln.strip()
            if not s or _is_running_header(s):
                continue

            m = _ENTRY_START_RE.match(s)
            if m:
                candidate_head = _clean_headword(m.group("head"))
                first_char = candidate_head[0].upper() if candidate_head else ""
                is_english_cont = candidate_head in {
                    "The", "See", "It", "In", "Or", "If", "As", "So", "To", "He", "She", "They",
                    "This", "That", "There", "Hence", "Thus", "Also", "Used", "From", "Our", "We",
                    "For", "But", "And", "Not", "With", "When", "Where", "Which", "Who", "What",
                    "Old", "English", "Irish", "Welsh", "Saxon", "French", "Note", "Dr", "Mr",
                }
                # Allow same letter, next 1-2 letters forward, or confirming a new section
                delta = ord(first_char) - ord(current_letter) if first_char.isalpha() else -99
                letter_ok = first_char.isalpha() and (0 <= delta <= 2)
                if candidate_head and len(candidate_head) >= 1 and not is_english_cont and letter_ok:
                    if cur_head is not None:
                        raw_entries.append((cur_head, " ".join(cur_body_parts)))
                    cur_head = (m.group("marker") or "") + m.group("head")
                    cur_body_parts = [m.group("body").strip()] if m.group("body").strip() else []
                    if delta > 0:
                        if pending_letter == first_char:
                            pending_count += 1
                        else:
                            pending_letter = first_char
                            pending_count = 1
                        if pending_count >= 2 or first_char in {"Q", "X"}:
                            current_letter = first_char
                            pending_letter = None
                            pending_count = 0
                    continue

            # Otherwise append as continuation of current entry body
            if cur_head is not None:
                cur_body_parts.append(s)

        if cur_head is not None:
            raw_entries.append((cur_head, " ".join(cur_body_parts)))

        units: list[YolaUnit] = []
        letter_line_counters: dict[str, int] = {}
        global_seq = 0

        for raw_head_block, body_text in raw_entries:
            gloss_clean, etym_note = _extract_gloss_and_etym(body_text)
            if not gloss_clean:
                continue

            # Split comma-separated headword variants (e.g., "Aamzil, Amezill, Aamezill")
            variants = [v.strip() for v in raw_head_block.split(",") if v.strip()]
            dialect = _detect_dialect(body_text)

            for raw_var in variants:
                cleaned_var = _clean_headword(raw_var)
                if not cleaned_var or not any(ch.isalpha() for ch in cleaned_var):
                    continue
                # Skip noisy OCR fragments
                if len(cleaned_var) > 35:
                    continue

                norm_res = self.normalizer.normalize(cleaned_var, orthography_system=self.meta.orthography_system)
                if not norm_res.text_norm or not any(ch.isalpha() for ch in norm_res.text_norm):
                    continue

                letter = norm_res.text_norm[0].upper()
                if not ("A" <= letter <= "Z"):
                    letter = "OTHER"
                doc_id = f"poole_1867_glossary_{letter}"
                letter_line_counters[doc_id] = letter_line_counters.get(doc_id, 0) + 1
                global_seq += 1

                unit_type: UnitType = "phrase" if " " in norm_res.text_norm else "word"
                # Short gloss for Layer 5 (first clause, max 120 chars); full gloss in translation_en
                short_gloss = re.split(r"[;.]", gloss_clean)[0].strip()[:120]
                if unit_type == "word":
                    morph_seg, gold_level = segment_yola_word(norm_res.text_norm, short_gloss)
                else:
                    morph_seg, gold_level = "", "unsegmented"

                units.append(
                    YolaUnit(
                        id=f"YOL-POOLE1867-GLOS-{global_seq:04d}",
                        source_id=self.source_id,
                        doc_id=doc_id,
                        line_num=letter_line_counters[doc_id],
                        dialect=dialect,
                        period=self.meta.period,
                        script_original="latin",
                        text_original=raw_var.strip(),
                        text_translit=norm_res.text_translit,
                        text_norm=norm_res.text_norm,
                        morph_seg=morph_seg,
                        gloss=short_gloss,
                        gloss_status="attested",
                        boundary_gold_level=gold_level,
                        translation_en=gloss_clean[:400],
                        etymology_note=etym_note[:400],
                        unit_type=unit_type,
                        confidence="high" if not re.search(r"[^A-Za-z'\-\s]", cleaned_var) else "medium",
                        rules_version=norm_res.rules_version,
                    )
                )

        return units
