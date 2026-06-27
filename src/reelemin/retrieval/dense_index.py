from __future__ import annotations

import json
from typing import Any

from reelemin.models.schemas import Chunk


class DenseIndex:
    """Wraps a chromadb collection. The client is injected (an
    ephemeral in-process client in tests, an HttpClient against the
    `chroma` container in production) so this class doesn't care which.

    Chroma's default embedding function (a local ONNX MiniLM model,
    not an API call) is what actually embeds the text -- no API key
    required for retrieval to work, only for the optional answer-
    synthesis step downstream.
    """

    def __init__(self, client: Any, collection_name: str) -> None:
        self._collection = client.get_or_create_collection(collection_name)

    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "state": c.state,
                    "source_url": c.source_url,
                    "page": c.page,
                    "species": json.dumps(c.species),
                    "waterbodies": json.dumps(c.waterbodies),
                }
                for c in chunks
            ],
        )

    def search(self, query: str, top_k: int) -> list[tuple[Chunk, float]]:
        if self._collection.count() == 0:
            return []
        result = self._collection.query(query_texts=[query], n_results=top_k)
        chunks_with_distance = []
        for chunk_id, document, metadata, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            chunk = Chunk(
                chunk_id=chunk_id,
                state=metadata["state"],
                source_url=metadata["source_url"],
                page=metadata["page"],
                text=document,
                species=json.loads(metadata["species"]),
                waterbodies=json.loads(metadata["waterbodies"]),
            )
            # Chroma returns a distance (lower = closer); invert so
            # higher is better, matching BM25's score direction for the
            # fusion step in hybrid.py.
            chunks_with_distance.append((chunk, 1.0 / (1.0 + distance)))
        return chunks_with_distance
