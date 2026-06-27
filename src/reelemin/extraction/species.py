"""Gazetteer + regex species extraction.

Not an ML NER model: no labeled training data exists for "is this span
a fish species mention" in regulation text, and a ~40-term gazetteer of
North American gamefish covers the overwhelming majority of real
mentions in these documents (verified against the actual committed
data, not assumed). Matched longest-name-first and removed from a
working copy of the text as they're found, so "Rainbow Trout" is
recorded once, not double-counted as itself plus a separate "Trout" hit.
"""

from __future__ import annotations

import re

SPECIES = [
    "Chinook salmon",
    "Coho salmon",
    "Sockeye salmon",
    "Pink salmon",
    "Chum salmon",
    "Atlantic salmon",
    "Kokanee",
    "Steelhead",
    "Rainbow trout",
    "Cutthroat trout",
    "Brown trout",
    "Brook trout",
    "Lake trout",
    "Bull trout",
    "Golden trout",
    "Dolly Varden",
    "Whitefish",
    "Grayling",
    "Largemouth bass",
    "Smallmouth bass",
    "Striped bass",
    "White bass",
    "Walleye",
    "White sturgeon",
    "Green sturgeon",
    "Sturgeon",
    "Halibut",
    "Black crappie",
    "White crappie",
    "Crappie",
    "Yellow perch",
    "Perch",
    "Channel catfish",
    "Catfish",
    "Bluegill",
    "Northern pike",
    "Muskellunge",
    "Shad",
    "Carp",
    "Sunfish",
    "Salmon",
    "Trout",
    "Bass",
]

# Longest first so multi-word species are matched before the generic
# single-word terms they contain (e.g. "Rainbow trout" before "Trout").
_ORDERED = sorted(SPECIES, key=len, reverse=True)
_PATTERNS = [(name, re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)) for name in _ORDERED]


def extract_species(text: str) -> list[str]:
    found: list[str] = []
    working = text
    for name, pattern in _PATTERNS:
        if pattern.search(working):
            found.append(name)
            working = pattern.sub(" ", working)
    return found
