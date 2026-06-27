"""One-shot: loads the committed regulation text, chunks it, extracts
entities, and writes to Chroma + Neo4j. Run once before the api service
starts (the `ingest` service in docker-compose) -- the same one-shot
pattern as the `migrate` step in PulsePay/PNWater/IntelliPatch, which
exists specifically to avoid multiple processes racing to write the
same data to a fresh database.
"""

from __future__ import annotations

import logging
import time

import chromadb
from neo4j import GraphDatabase

from reelemin.config import settings
from reelemin.extraction.species import extract_species
from reelemin.extraction.waterbody import extract_waterbodies
from reelemin.graph.neo4j_client import GraphClient
from reelemin.parsing.chunker import chunk_pages
from reelemin.parsing.loader import load_all_pages
from reelemin.retrieval.dense_index import DenseIndex

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _wait_for_chroma(client: chromadb.HttpClient, attempts: int = 20, delay_seconds: float = 3.0) -> None:
    """The official chromadb/chroma image has no shell tools to write a
    Docker HEALTHCHECK against (no curl, no wget, no python3 on PATH --
    checked by hand), so docker-compose's `service_started` is the best
    dependency ordering available; "started" doesn't mean "accepting
    connections yet." Retrying here instead of failing on the first
    connection attempt.
    """
    for attempt in range(1, attempts + 1):
        try:
            client.heartbeat()
            return
        except Exception as exc:
            logger.info("chroma not ready yet (attempt %d/%d): %s", attempt, attempts, exc)
            time.sleep(delay_seconds)
    raise RuntimeError(f"chroma did not become ready after {attempts} attempts")


def main() -> None:
    pages = load_all_pages()
    chunks = chunk_pages(pages)
    for c in chunks:
        c.species = extract_species(c.text)
        c.waterbodies = extract_waterbodies(c.text)
    logger.info("loaded %d pages, %d chunks", len(pages), len(chunks))

    chroma_client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    _wait_for_chroma(chroma_client)
    dense_index = DenseIndex(chroma_client, settings.chroma_collection)
    dense_index.add_chunks(chunks)
    logger.info("wrote %d chunks to chroma", len(chunks))

    driver = GraphDatabase.driver(
        settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password)
    )
    graph = GraphClient(driver)
    graph.write_chunks(chunks)
    graph.close()
    logger.info("wrote %d chunks to neo4j", len(chunks))


if __name__ == "__main__":
    main()
