"""Connector for Jacob Poole (1867), ed. William Barnes — Songs, Metrical Pieces, Dialogue & 1836 Address (pp. 83-118).

Parses the facing-page Forth (Yola) and English texts from pp. 83-118 of
`poole_1867_djvu.txt`, assigning each piece its own stable `doc_id` for
document-grouped train/test splitting without leakage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from src.connectors.base import LicenseGate
from src.database.schema import DialectId, UnitType, YolaUnit
from src.normalize.orthography import YolaOrthographyNormalizer

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_PATH = REPO_ROOT / "data" / "raw" / "poole_1867" / "poole_1867_djvu.txt"


@dataclass(frozen=True)
class PieceSpec:
    doc_id: str
    title: str
    start_line: int  # 1-based inclusive
    end_line: int    # 1-based inclusive
    dialect: DialectId
    unit_type: UnitType
    period: str


# Exact line spans verified against poole_1867_djvu.txt (pp. 83-118)
POOLE_PIECES: tuple[PieceSpec, ...] = (
    PieceSpec("poole_1867_yola_zong", "A Yola Zong", 4095, 4356, "forth", "verse_line", "1788-1867"),
    PieceSpec("poole_1867_weddeen_ballymore", "The Weddeen o Ballymore", 4432, 4574, "forth", "verse_line", "1823-1867"),
    PieceSpec("poole_1867_answer_weddeen", "Verses in Answer to the Weddeen o Ballymore", 4675, 4740, "forth", "verse_line", "1823-1867"),
    PieceSpec("poole_1867_brides_portion", "The Bride's Portion", 4742, 4799, "forth", "verse_line", "1823-1867"),
    PieceSpec("poole_1867_casteale_cudde", "Casteale Cudde's Lamentation", 4752, 4903, "forth", "verse_line", "1823-1867"),
    PieceSpec("poole_1867_old_sow", "About an Old Sow going to be killed", 4905, 4983, "forth", "verse_line", "1823-1867"),
    PieceSpec("poole_1867_song", "Song", 4985, 5060, "forth", "verse_line", "1823-1867"),
    PieceSpec("poole_1867_jameen_gougeely", "Jameen Gougeely ee-pealthe", 5062, 5095, "forth", "verse_line", "1823-1867"),
    PieceSpec("poole_1867_dialogue", "Bit of Dialogue", 5099, 5128, "forth", "sentence", "1823-1867"),
    PieceSpec("poole_1867_address_1836", "Congratulatory Address to Earl Mulgrave (1836)", 5175, 5302, "forth_and_bargy", "sentence", "1836"),
)

_STANZA_NUM_RE = re.compile(r"^(?:[IVX]+|\d{1,2}|[IlS])\s*$")


def _is_page_or_title_noise(s: str) -> bool:
    u = s.upper()
    if not s or _STANZA_NUM_RE.match(s):
        return True
    if any(
        tok in u
        for tok in (
            "SONGS, ETC",
            "SONOS, ETC",
            "SONQS, ETC",
            "S0N08, ETC",
            "OF FORTH AND",
            "OP FORTH AND",
            "CONGRATULATORY ADDRESS",
            "GONGRATULATOBY ADDRESS",
            "NOTES TO THE",
            "AN OLD SONG",
            "A YOLA ZONG",
            "THE WEDDEEN",
            "THE WEDDING",
            "THE BRIDF",
            "LAMENTATION",
            "ABOUT AN OLD SOW",
            "JAMEEN",
            "JEMMY",
            "BIT OF DIALOGUE",
        )
    ):
        return True
    return False


def _is_forth_marker(s: str) -> bool:
    u = re.sub(r"[^A-Z]", "", s.upper())
    return u in {"FORTH", "FOBTH"}


def _is_english_marker(s: str) -> bool:
    u = re.sub(r"[^A-Z]", "", s.upper())
    return u in {"ENGLISH", "ENOLISH"}


def _extract_parallel_blocks(slice_lines: list[str]) -> tuple[list[str], list[str]]:
    """Extract FORTH (Yola) lines and ENGLISH lines from facing-page blocks."""
    mode: str | None = None
    yola_lines: list[str] = []
    eng_lines: list[str] = []

    for raw in slice_lines:
        s = re.sub(r"\s+", " ", raw).strip()
        if not s:
            continue
        if _is_forth_marker(s):
            mode = "yola"
            continue
        if _is_english_marker(s):
            mode = "eng"
            continue
        if _is_page_or_title_noise(s):
            continue
        if len(s) < 4:
            continue

        if mode == "yola":
            yola_lines.append(s)
        elif mode == "eng":
            # Merge wrapped lowercase continuation lines in facing-page English translations
            if eng_lines and s[0].islower() and len(s) < 42:
                eng_lines[-1] = f"{eng_lines[-1]} {s}"
            else:
                eng_lines.append(s)

    return yola_lines, eng_lines


class Poole1867VerseConnector:
    """Parse parallel Forth (Yola) verse, dialogue, and prose pieces from Poole (1867)."""

    source_id: str = "poole_1867_verse"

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
        global_seq = 0

        for spec in POOLE_PIECES:
            # Handle Bride's Portion vs Casteale Cudde sharing page 102/103 cleanly
            slice_lines = lines[spec.start_line - 1 : spec.end_line]
            yola_lines, eng_lines = _extract_parallel_blocks(slice_lines)

            # For Bride's Portion (lines 4742-4751 Yola only before Casteale Cudde header)
            if spec.doc_id == "poole_1867_brides_portion":
                # Keep only lines before Casteale Cudde
                bp_yola, _ = _extract_parallel_blocks(lines[4741:4751])
                _, bp_eng = _extract_parallel_blocks(lines[4788:4799])
                yola_lines, eng_lines = bp_yola, bp_eng

            for idx, yline in enumerate(yola_lines, start=1):
                norm_res = self.normalizer.normalize(yline, orthography_system=self.meta.orthography_system)
                if not norm_res.text_norm or len(norm_res.text_norm) < 3:
                    continue
                global_seq += 1
                eng_tr = eng_lines[idx - 1] if (idx - 1) < len(eng_lines) else ""

                units.append(
                    YolaUnit(
                        id=f"YOL-POOLE1867-VRS-{global_seq:04d}",
                        source_id=self.source_id,
                        doc_id=spec.doc_id,
                        line_num=idx,
                        dialect=spec.dialect,
                        period=spec.period,
                        script_original="latin",
                        text_original=yline,
                        text_translit=norm_res.text_translit,
                        text_norm=norm_res.text_norm,
                        morph_seg="",
                        gloss=eng_tr[:160],
                        gloss_status="attested" if eng_tr else "unverified",
                        boundary_gold_level="unsegmented",
                        translation_en=eng_tr,
                        etymology_note=f"Poole/Barnes (1867): {spec.title}",
                        unit_type=spec.unit_type,
                        confidence="medium",
                        rules_version=norm_res.rules_version,
                    )
                )

        return units
