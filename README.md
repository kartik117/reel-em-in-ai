# Reel 'em In AI

RAG + knowledge-graph assistant for US state fishing regulations. Scrapes and parses 50 state fishing regulation PDFs, indexes them with hybrid BM25 + dense retrieval plus a Neo4j graph connecting species, location, and season, and returns cited answers on a map-based UI.

## Planned architecture

```
State regulation PDFs -> scraper (BeautifulSoup) -> pdfplumber parse
                                                          |
                                                          v
                                        Chroma (dense) + BM25 (sparse) + Neo4j (species/location/season graph)
                                                          |
                                                          v
                                        LangChain hybrid retrieval -> cited answer -> Next.js + Mapbox UI
```

## Planned stack

Chroma · Neo4j · LangChain (hybrid BM25 + graph retrieval) · pdfplumber · FastAPI · Next.js + Mapbox GL JS · PostgreSQL · BeautifulSoup

## Status

Planned — design complete, scaffolding in progress. Target: 50 state PDFs indexed with grounded, cited answers.
