"""Connector for Charles Vallancey (1788) — Vocabulary and 'A Yola Zong'.

Primary source:
  Vallancey, Charles (1788). Memoir of the Language, Manners, and Customs of an
  Anglo-Saxon Colony Settled in the Baronies of Forth and Bargie, in the County
  of Wexford, Ireland, in 1167, 1168, and 1169.
  Transactions of the Royal Irish Academy, Vol. 2 (Antiquities), pp. 19-41.
  (Public Domain; Internet Archive: jstor-30079249)
"""

from __future__ import annotations

import re
from pathlib import Path

from src.connectors.base import LicenseGate
from src.database.schema import UnitType, YolaUnit
from src.normalize.morphology import segment_yola_word
from src.normalize.orthography import YolaOrthographyNormalizer

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_PATH = REPO_ROOT / "data" / "raw" / "vallancey_1788" / "vallancey_1788_djvu.txt"

_LETTER_HEADER_RE = re.compile(r"^([A-Z])\.\s*$")
_PAGE_MARKER_RE = re.compile(r"^\[.*\]$|^r\s*\d+\s*\]$|^\d+$")
_VOCAB_ENTRY_RE = re.compile(r"^(?P<head>[A-Za-z][A-Za-z'\-\s]{0,24}?),\s*(?P<gloss>.+)$")


class Vallancey1788Connector:
    """Parse Vallancey (1788) Yola vocabulary and 'A Yola Zong' into YolaUnit records."""

    source_id: str = "vallancey_1788_memoir"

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
        units: list[YolaUnit] = []
        seq = 0

        # 1) Parse Vocabulary section (between "FORTH and BARGIE." and "OLD SONG,")
        vocab_start = 0
        vocab_end = len(lines)
        song_start = len(lines)
        eng_song_start = len(lines)

        for i, ln in enumerate(lines):
            u = ln.strip().upper()
            if u == "FORTH AND BARGIE." and i > 350:
                vocab_start = i + 1
            elif u.startswith("OLD SONG") and i > vocab_start:
                vocab_end = i
            elif u.startswith("A YOLA ZONG.") and i > vocab_end:
                song_start = i + 1
            elif u == "AN OLD SONG." and i > song_start:
                eng_song_start = i + 1

        current_letter = "A"
        doc_counters: dict[str, int] = {}

        for raw in lines[vocab_start:vocab_end]:
            s = re.sub(r"\s+", " ", raw).strip()
            if not s or _PAGE_MARKER_RE.match(s):
                continue
            lm = _LETTER_HEADER_RE.match(s)
            if lm:
                current_letter = lm.group(1)
                continue

            em = _VOCAB_ENTRY_RE.match(s)
            if not em:
                continue

            head = em.group("head").strip()
            gloss = em.group("gloss").strip(" .;,")

            # Filter out obvious OCR non-headword fragments or long prose lines
            if len(head) < 2 or len(head.split()) > 3 or not gloss:
                continue
            if not head[0].isalpha():
                continue

            norm_res = self.normalizer.normalize(head, orthography_system=self.meta.orthography_system)
            if not norm_res.text_norm or len(norm_res.text_norm) < 2:
                continue

            doc_id = f"vallancey_1788_vocab_{current_letter}"
            doc_counters[doc_id] = doc_counters.get(doc_id, 0) + 1
            seq += 1
            unit_type: UnitType = "phrase" if " " in norm_res.text_norm else "word"
            if unit_type == "word":
                morph_seg, gold_level = segment_yola_word(norm_res.text_norm, gloss[:120])
            else:
                morph_seg, gold_level = "", "unsegmented"

            units.append(
                YolaUnit(
                    id=f"YOL-VAL1788-VOC-{seq:04d}",
                    source_id=self.source_id,
                    doc_id=doc_id,
                    line_num=doc_counters[doc_id],
                    dialect="forth_and_bargy",
                    period="1788",
                    script_original="latin",
                    text_original=head,
                    text_translit=norm_res.text_translit,
                    text_norm=norm_res.text_norm,
                    morph_seg=morph_seg,
                    gloss=gloss[:120],
                    gloss_status="attested",
                    boundary_gold_level=gold_level,
                    translation_en=gloss[:300],
                    etymology_note="Vallancey (1788), Trans. Royal Irish Academy Vol. 2",
                    unit_type=unit_type,
                    confidence="medium",
                    rules_version=norm_res.rules_version,
                )
            )

        # 2) Parse "A Yola Zong" (Vallancey 1788 version) with parallel English lines
        yola_song_lines: list[str] = []
        eng_song_lines: list[str] = []

        for raw in lines[song_start : eng_song_start - 1]:
            s = re.sub(r"\s+", " ", raw).strip()
            if not s or _PAGE_MARKER_RE.match(s) or len(s) < 12 or s.upper() == "AN OLD SONG.":
                continue
            yola_song_lines.append(s)

        for raw in lines[eng_song_start:]:
            s = re.sub(r"\s+", " ", raw).strip()
            if not s or _PAGE_MARKER_RE.match(s):
                continue
            if s.startswith("I.") or s.startswith("He it") or len(s) < 12:
                continue
            eng_song_lines.append(s)
            if len(eng_song_lines) >= len(yola_song_lines):
                break

        for idx, yline in enumerate(yola_song_lines, start=1):
            norm_res = self.normalizer.normalize(yline, orthography_system=self.meta.orthography_system)
            if not norm_res.text_norm:
                continue
            seq += 1
            eng_tr = eng_song_lines[idx - 1] if (idx - 1) < len(eng_song_lines) else ""
            units.append(
                YolaUnit(
                    id=f"YOL-VAL1788-SNG-{idx:04d}",
                    source_id=self.source_id,
                    doc_id="vallancey_1788_yola_zong",
                    line_num=idx,
                    dialect="forth",
                    period="1788",
                    script_original="latin",
                    text_original=yline,
                    text_translit=norm_res.text_translit,
                    text_norm=norm_res.text_norm,
                    morph_seg="",
                    gloss=eng_tr[:160],
                    gloss_status="attested" if eng_tr else "unverified",
                    boundary_gold_level="unsegmented",
                    translation_en=eng_tr,
                    etymology_note="Vallancey (1788): A Yola Zong",
                    unit_type="verse_line",
                    confidence="medium",
                    rules_version=norm_res.rules_version,
                )
            )

        return units
