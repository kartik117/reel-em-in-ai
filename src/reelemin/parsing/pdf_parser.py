"""Real PDF text extraction via pdfplumber.

Not used at runtime by the api or ingest services -- they load the
already-extracted text committed in data/raw_regulations/ (see
loader.py). This module exists for re-ingestion: re-running it against
a freshly downloaded PDF is how that committed data was produced in
the first place, and how it'd be refreshed if a state re-publishes its
regulations.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pdfplumber

from reelemin.models.schemas import RawPage

logging.getLogger("pdfminer").setLevel(logging.ERROR)


def extract_pages(pdf_path: Path, state: str, source_url: str) -> list[RawPage]:
    pages: list[RawPage] = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(RawPage(state=state, source_url=source_url, page=i + 1, text=text))
    return pages
