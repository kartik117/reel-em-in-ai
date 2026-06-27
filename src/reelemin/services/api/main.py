from __future__ import annotations

import logging
from collections import Counter
from contextlib import asynccontextmanager

import chromadb
from fastapi import FastAPI
from neo4j import GraphDatabase
from prometheus_client import Counter as PromCounter, make_asgi_app
from pydantic import BaseModel

from reelemin.config import settings
from reelemin.extraction.species import extract_species
from reelemin.extraction.waterbody import extract_waterbodies
from reelemin.graph.neo4j_client import GraphClient
from reelemin.parsing.chunker import chunk_pages
from reelemin.parsing.loader import load_all_pages
from reelemin.qa.answer import answer_query
from reelemin.retrieval.bm25_index import Bm25Index
from reelemin.retrieval.dense_index import DenseIndex

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

questions_answered_total = PromCounter(
    "reelemin_questions_answered_total", "Questions answered", ["llm_synthesized"]
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # BM25 is rebuilt in-memory from the same committed text every
    # startup -- cheap (well under a second for ~2,800 chunks), so
    # there's no separate persistence step for it the way there is for
    # Chroma and Neo4j (both written once by the `ingest` service).
    pages = load_all_pages()
    chunks = chunk_pages(pages)
    for c in chunks:
        c.species = extract_species(c.text)
        c.waterbodies = extract_waterbodies(c.text)

    app.state.bm25_index = Bm25Index(chunks)
    app.state.states = sorted({c.state for c in chunks})
    app.state.species_counts = Counter(s for c in chunks for s in c.species)

    chroma_client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    app.state.dense_index = DenseIndex(chroma_client, settings.chroma_collection)

    driver = GraphDatabase.driver(
        settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password)
    )
    app.state.graph = GraphClient(driver)

    yield
    app.state.graph.close()


app = FastAPI(title="reelemin-api", lifespan=lifespan)
app.mount("/metrics", make_asgi_app())


class AskRequest(BaseModel):
    query: str


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/states")
async def list_states() -> dict:
    return {"states": app.state.states, "top_species": app.state.species_counts.most_common(10)}


@app.post("/ask")
async def ask(request: AskRequest) -> dict:
    answer = answer_query(
        request.query, app.state.bm25_index, app.state.dense_index, app.state.graph
    )
    questions_answered_total.labels(llm_synthesized=str(answer.llm_synthesized)).inc()
    return answer.model_dump()
