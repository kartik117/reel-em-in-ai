from __future__ import annotations

from rank_bm25 import BM25Okapi

from reelemin.models.schemas import Chunk


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


class Bm25Index:
    """In-memory sparse index, rebuilt from the committed regulation
    text on every process startup -- cheap enough (under a second for
    ~2,800 chunks) that persisting it isn't worth the complexity.
    """

    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        self._by_id = {c.chunk_id: c for c in chunks}
        self._bm25 = BM25Okapi([_tokenize(c.text) for c in chunks]) if chunks else None

    def get(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    def search(self, query: str, top_k: int) -> list[tuple[Chunk, float]]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(zip(self._chunks, scores), key=lambda pair: pair[1], reverse=True)
        return [(chunk, float(score)) for chunk, score in ranked[:top_k] if score > 0]
