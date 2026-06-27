"""Loads the committed, already-extracted regulation text.

data/raw_regulations/*.json was produced by running pdf_parser.extract_pages
against real PDFs downloaded from each state wildlife agency on
2026-06-26 -- see each file's source_url field, and the README for the
full list. Loading from these committed files instead of fetching PDFs
at startup means the app works offline and in CI without depending on
five different state government websites staying up.
"""

from __future__ import annotations

import json
from pathlib import Path

from reelemin.config import settings
from reelemin.models.schemas import RawPage

RAW_REGULATIONS_DIR = Path(settings.raw_regulations_dir)


def load_all_pages(raw_regulations_dir: Path = RAW_REGULATIONS_DIR) -> list[RawPage]:
    pages: list[RawPage] = []
    for path in sorted(raw_regulations_dir.glob("*.json")):
        data = json.loads(path.read_text())
        for page in data["pages"]:
            pages.append(
                RawPage(
                    state=data["state"],
                    source_url=data["source_url"],
                    page=page["page"],
                    text=page["text"],
                )
            )
    return pages
