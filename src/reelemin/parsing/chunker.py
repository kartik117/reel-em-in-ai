"""Splits page text into overlapping fixed-size chunks.

Fixed-size sliding-window chunking, not sentence/paragraph-aware: these
PDFs are tabular regulation grids (species/date/rule columns extracted
as run-together text by pdfplumber, not prose), so paragraph boundaries
don't mean much here anyway. The overlap exists so a rule that pdfplumber
happened to split across a chunk boundary still appears whole in at
least one chunk.
"""

from __future__ import annotations

from reelemin.config import settings
from reelemin.models.schemas import Chunk, RawPage


def chunk_page(page: RawPage, chunk_size: int, overlap: int) -> list[Chunk]:
    text = page.text
    chunks: list[Chunk] = []
    start = 0
    index = 0
    step = max(chunk_size - overlap, 1)

    while start < len(text):
        end = start + chunk_size
        piece = text[start:end].strip()
        if piece:
            chunks.append(
                Chunk(
                    chunk_id=f"{page.state}-p{page.page}-c{index}",
                    state=page.state,
                    source_url=page.source_url,
                    page=page.page,
                    text=piece,
                )
            )
            index += 1
        if end >= len(text):
            break
        start += step

    return chunks


def chunk_pages(
    pages: list[RawPage], chunk_size: int | None = None, overlap: int | None = None
) -> list[Chunk]:
    chunk_size = chunk_size or settings.chunk_size_chars
    overlap = overlap or settings.chunk_overlap_chars
    chunks: list[Chunk] = []
    for page in pages:
        chunks.extend(chunk_page(page, chunk_size, overlap))
    return chunks
