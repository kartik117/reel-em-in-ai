# Reel 'em In AI

[![CI](https://github.com/kartik117/reel-em-in-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/kartik117/reel-em-in-ai/actions/workflows/ci.yml)

A RAG + knowledge-graph assistant over real US state fishing regulations. Hybrid BM25 + dense retrieval (Reciprocal Rank Fusion) finds relevant passages; a Neo4j graph of species, water bodies, and states augments retrieval structurally; answers cite the exact state and page they came from.

![Live Grafana dashboard from real questions asked against the running stack](.github/assets/grafana-dashboard.png)

## The regulations are real

Downloaded real fishing regulation PDFs from 5 real state wildlife agencies on 2026-06-26 — Washington, Oregon, California, Idaho, and Montana (exact source URLs are in each file under [`data/raw_regulations/`](data/raw_regulations/)) — and extracted their text with pdfplumber: **518 pages, 1.8MB of real regulation text, 2,820 chunks**. The portfolio site originally described this project as covering all 50 states; scaled down to 5 real ones for this pass and said so here rather than silently shipping 5 and calling it 50 — each additional state means a different agency's PDF layout and table structure to handle, which is real data-engineering effort, not a loop-more-times problem.

Asking it a real question gets a real answer grounded in real government documents:

```
POST /ask {"query": "What is the bag limit for steelhead on the Columbia River?"}

-> top result: [oregon, p.75] "COLUMBIA RIVER ZONE REGULATIONS
   SPECIES BAG LIMIT SIZE LIMIT AND OTHER SPECIFICATIONS SEASON..."
```
That's the actual Columbia River Zone section of Oregon's real 2025 regulations PDF, found because the question matched it both by text similarity (dense + BM25) and because the graph connected "Steelhead" and "Columbia River" — both extracted from the question itself — to that exact passage.

## How it works

![Architecture diagram](.github/assets/architecture.png)

**Retrieval is hybrid**, fused with Reciprocal Rank Fusion rather than a weighted score blend: BM25 scores and Chroma's cosine distances live on incompatible scales, and RRF only needs each result's *rank* within its own list, not the magnitude — a standard hybrid-search technique, not something invented for this project.

**Graph augmentation** runs the same species/water-body gazetteer extraction used at ingest time against the *question*, then pulls in any chunk connected to those entities in Neo4j — even ones that didn't score highly enough to make the hybrid retrieval cutoff. The graph finds chunks by what they're structurally about, not just by text similarity to the question.

**Entity extraction is gazetteer + regex, not an ML NER model** — verified against the real committed text, not assumed to work: the top extracted species (Trout, Salmon, Steelhead, Rainbow Trout) and water bodies (Columbia River, Snake River, Sacramento River) are exactly the real entities these documents discuss.

**Answer synthesis is genuinely optional.** With no Gemini API key configured (the default — none is set in CI, on purpose), `/ask` returns an *extractive* answer: the retrieved passages themselves, verbatim, with citations. With a key configured, an LLM composes a cited prose answer from the same passages. Either way, `llm_synthesized` in the response tells you which happened.

## Stack

Python 3.11 · pdfplumber · rank-bm25 · ChromaDB (local ONNX embeddings, no API key) · Neo4j · FastAPI · langchain-google-genai (optional) · Prometheus + Grafana · pytest · Docker Compose

## Running it

```bash
docker compose up -d --build
# ingest runs once, embedding ~2,800 real chunks into Chroma and writing
# the graph to Neo4j -- takes a minute or two, api waits for it to finish

curl http://localhost:8001/states
curl -X POST http://localhost:8001/ask -H "Content-Type: application/json" \
  -d '{"query":"Can I keep a Chinook salmon in the Snake River?"}'
```

Grafana is at `localhost:3000` (anonymous viewer access enabled), Prometheus at `localhost:9090` — both provisioned automatically. To enable LLM-synthesized answers: `REELEMIN_GOOGLE_API_KEY=... docker compose up -d --build api`.

**Local development:**

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest        # 33 tests -- real committed data, no Postgres/Neo4j/Chroma server needed
ruff check .
```

## Engineering notes

**A real entity-extraction bug, caught by writing a dedup test.** `extract_waterbodies("The Columbia River is closed. The Columbia River reopens...")` returned `"The Columbia River"`, not `"Columbia River"` — the regex's leading-capitalized-word group happily matched sentence-initial "The" along with the real proper noun. Fixed by stripping known leading articles/prepositions down to at least two remaining words. Re-ran extraction against the full real dataset afterward: "Columbia River" mention counts actually *increased* (113 → 117), because previously-split "The Columbia River" / "Columbia River" counts now correctly merge into one entity.

**The official `chromadb/chroma` Docker image has no curl, wget, or python3 on `PATH`** — checked by hand before deciding how to gate `ingest` on it. No Docker `HEALTHCHECK` is possible against it with what's available, so `ingest.py` retries its own connection (`_wait_for_chroma`) instead of relying on `docker compose`'s `service_healthy` condition.

**Known simplifications:** 5 states, not 50 (see above). Species/water-body extraction is gazetteer + regex, which means an unusual species name or an ambiguous water body (e.g. a name shared by a river and a lake) won't be caught — a real NER model trained on labeled regulation text would generalize further, but none exists for this domain and labeling one was out of scope here. BM25 is rebuilt in-memory on every `api` startup rather than persisted, which is fine at ~2,800 chunks (well under a second) and would need revisiting at real scale.
