"""Versioned deterministic Unicode NFC orthography normalizer for Yola (yola1237 / yol).

Pipeline layers (strictly immutable — never overwrite `text_original`):
  1. `text_original`: untouched diplomatic text from primary source (Poole 1867 / Vallancey 1788)
  2. `text_translit`: cleaned NFC diplomatic form (editorial whitespace/typographic quotes normalized, case preserved)
  3. `text_norm`: Unicode NFC normalized surface form (lowercase, versioned rules in config/orthography_rules.v1.json)
  4. `morph_seg`: reserved for v0.2.0 morpheme segmentation (empty in v0.1.0)
  5. `gloss`: English gloss / definition from primary source
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RULES_PATH = REPO_ROOT / "config" / "orthography_rules.v1.json"

_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class NormalizationResult:
    text_original: str
    text_translit: str
    text_norm: str
    orthography_system: str
    rules_version: str
    applied_rule_ids: tuple[str, ...]


class YolaOrthographyNormalizer:
    """Multi-source versioned NFC orthography normalizer for Yola."""

    def __init__(self, rules_path: Path = DEFAULT_RULES_PATH) -> None:
        self.rules_path = rules_path
        data: dict[str, Any] = json.loads(rules_path.read_text(encoding="utf-8"))
        self.version: str = data["version"]
        self._pre = [(r["id"], re.compile(r["pattern"]), r["replacement"]) for r in data["global_pre_rules"]]
        self._sources: dict[str, list[tuple[str, re.Pattern[str], str]]] = {
            src: [(r["id"], re.compile(r["pattern"]), r["replacement"]) for r in rules]
            for src, rules in data["source_rules"].items()
        }
        self._post = [(r["id"], re.compile(r["pattern"]), r["replacement"]) for r in data["global_post_rules"]]

    def normalize(
        self,
        text_original: str,
        orthography_system: str = "poole_1867_latin",
    ) -> NormalizationResult:
        """Compute immutable diplomatic-cleaned and normalized layers from `text_original`."""
        if orthography_system not in self._sources:
            raise ValueError(
                f"Unknown orthography_system '{orthography_system}'. "
                f"Expected one of {sorted(self._sources)}"
            )

        # Layer 1: original preserved untouched (only outer whitespace trimmed)
        orig_preserved = text_original.strip()

        # Layer 2: cleaned NFC diplomatic form (preserves original casing, normalizes Unicode NFC & whitespace)
        translit = _WS_RE.sub(" ", unicodedata.normalize("NFC", orig_preserved)).strip()
        translit = translit.replace("\u2018", "'").replace("\u2019", "'").replace("\u017f", "s")

        # Layer 3: versioned deterministic normalization
        text = unicodedata.normalize("NFC", orig_preserved).strip().lower()
        applied: list[str] = []

        for rule_id, pattern, repl in self._pre:
            new_text = pattern.sub(repl, text)
            if new_text != text:
                applied.append(rule_id)
                text = new_text

        for rule_id, pattern, repl in self._sources[orthography_system]:
            new_text = pattern.sub(repl, text)
            if new_text != text:
                applied.append(rule_id)
                text = new_text

        for rule_id, pattern, repl in self._post:
            new_text = pattern.sub(repl, text)
            if new_text != text:
                applied.append(rule_id)
                text = new_text

        text_norm = unicodedata.normalize("NFC", text.strip())

        return NormalizationResult(
            text_original=orig_preserved,
            text_translit=translit,
            text_norm=text_norm,
            orthography_system=orthography_system,
            rules_version=self.version,
            applied_rule_ids=tuple(applied),
        )
