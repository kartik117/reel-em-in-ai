"""Answers a query by combining hybrid retrieval with graph
augmentation, then either synthesizing a cited answer with an LLM or
falling back to an extractive answer (the retrieved passages
themselves, verbatim) when no API key is configured.

Graph augmentation: a query mentioning a species and/or water body
(extracted with the same gazetteer used at ingest time) pulls in
chunks connected to *both* in the graph, even if they didn't score
highly enough to make the hybrid retrieval cutoff -- the graph finds
chunks by what they're structurally about, not just by text similarity
to the query.
"""

from __future__ import annotations

import logging
from typing import Protocol

from reelemin.config import settings
from reelemin.extraction.species import extract_species
from reelemin.extraction.waterbody import extract_waterbodies
from reelemin.models.schemas import Answer, Chunk, Citation
from reelemin.qa.llm import get_llm_client
from reelemin.retrieval.bm25_index import Bm25Index
from reelemin.retrieval.dense_index import DenseIndex
from reelemin.retrieval.hybrid import hybrid_search

logger = logging.getLogger(__name__)


class GraphLookup(Protocol):
    def query_chunk_ids(
        self, state: str | None, species: str | None, waterbody: str | None, limit: int
    ) -> list[str]: ...


def _graph_augment(query: str, bm25_index: Bm25Index, graph: GraphLookup | None) -> list[Chunk]:
    if graph is None:
        return []

    species_mentions = extract_species(query) or [None]
    waterbody_mentions = extract_waterbodies(query) or [None]

    found: list[Chunk] = []
    for species in species_mentions:
        for waterbody in waterbody_mentions:
            if species is None and waterbody is None:
                continue
            for chunk_id in graph.query_chunk_ids(
                state=None, species=species, waterbody=waterbody, limit=5
            ):
                chunk = bm25_index.get(chunk_id)
                if chunk is not None:
                    found.append(chunk)
    return found


def _extractive_answer(chunks: list[Chunk]) -> str:
    if not chunks:
        return "No matching regulation text was found for this query."
    snippets = [f"[{c.state}, p.{c.page}] {c.text[:300].strip()}" for c in chunks[:3]]
    return "Relevant regulation text:\n\n" + "\n\n".join(snippets)


def _llm_answer(query: str, chunks: list[Chunk]) -> str | None:
    client = get_llm_client()
    if client is None:
        return None

    context = "\n\n".join(f"[{c.state}, p.{c.page}] {c.text}" for c in chunks)
    try:
        response = client.invoke(
            "Answer the question using only the regulation excerpts below. Cite the state and "
            "page for every claim. If the excerpts don't answer the question, say so.\n\n"
            f"Question: {query}\n\nExcerpts:\n{context}"
        )
        return (response.content or "").strip() or None
    except Exception:
        logger.exception("LLM answer synthesis failed; falling back to extractive answer")
        return None


def answer_query(
    query: str,
    bm25_index: Bm25Index,
    dense_index: DenseIndex,
    graph: GraphLookup | None = None,
    top_k: int | None = None,
) -> Answer:
    top_k = top_k or settings.retrieval_top_k
    hybrid_results = hybrid_search(query, bm25_index, dense_index, top_k)
    hybrid_chunks = [chunk for chunk, _ in hybrid_results]

    seen_ids = {c.chunk_id for c in hybrid_chunks}
    graph_chunks = [c for c in _graph_augment(query, bm25_index, graph) if c.chunk_id not in seen_ids]

    combined = hybrid_chunks + graph_chunks

    llm_text = _llm_answer(query, combined) if combined else None
    answer_text = llm_text or _extractive_answer(combined)

    citations = [
        Citation(chunk_id=c.chunk_id, state=c.state, page=c.page, source_url=c.source_url, snippet=c.text[:200])
        for c in combined
    ]

    return Answer(answer=answer_text, citations=citations, llm_synthesized=llm_text is not None)
