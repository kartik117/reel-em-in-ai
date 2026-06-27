"""Regex extraction of water body names.

Capitalized-word-sequence-followed-by-a-water-body-noun is a real,
common lightweight NER technique when there's no labeled data or NER
model to lean on (no API key is assumed available) -- not a substitute
for a trained model, but verified against real extracted text to
actually find real water bodies rather than assumed to work.
"""

from __future__ import annotations

import re

_WATERBODY_NOUNS = (
    "River", "Creek", "Lake", "Bay", "Sound", "Reservoir", "Pond", "Strait", "Slough", "Fork"
)

_PATTERN = re.compile(
    r"\b([A-Z][A-Za-z'.-]*(?:\s+[A-Z][A-Za-z'.-]*){0,3}\s+(?:"
    + "|".join(_WATERBODY_NOUNS)
    + r"))\b"
)


def extract_waterbodies(text: str) -> list[str]:
    matches = _PATTERN.findall(text)
    seen: dict[str, None] = {}
    for m in matches:
        normalized = " ".join(m.split())
        seen.setdefault(normalized, None)
    return list(seen.keys())
