"""Reciprocal Rank Fusion of BM25 (sparse) and Chroma (dense) results.

RRF rather than a weighted sum of raw scores: BM25 scores and cosine
distances live on completely different, incomparable scales, and
RRF only needs each result's *rank* within its own list, not the
score's magnitude -- a real, standard hybrid-search technique for
exactly this reason, not something invented for this project.
"""

from __future__ import annotations

from reelemin.models.schemas import Chunk
from reelemin.retrieval.bm25_index import Bm25Index
from reelemin.retrieval.dense_index import DenseIndex

RRF_K = 60


def hybrid_search(
    query: str, bm25_index: Bm25Index, dense_index: DenseIndex, top_k: int
) -> list[tuple[Chunk, float]]:
    bm25_results = bm25_index.search(query, top_k=top_k * 2)
    dense_results = dense_index.search(query, top_k=top_k * 2)

    scores: dict[str, float] = {}
    chunks_by_id: dict[str, Chunk] = {}

    for results in (bm25_results, dense_results):
        for rank, (chunk, _) in enumerate(results):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
            chunks_by_id[chunk.chunk_id] = chunk

    ranked_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [(chunks_by_id[cid], scores[cid]) for cid in ranked_ids[:top_k]]
