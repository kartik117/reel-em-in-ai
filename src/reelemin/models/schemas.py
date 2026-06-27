from __future__ import annotations

from pydantic import BaseModel


class RawPage(BaseModel):
    state: str
    source_url: str
    page: int
    text: str


class Chunk(BaseModel):
    chunk_id: str
    state: str
    source_url: str
    page: int
    text: str
    species: list[str] = []
    waterbodies: list[str] = []


class Citation(BaseModel):
    chunk_id: str
    state: str
    page: int
    source_url: str
    snippet: str


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    llm_synthesized: bool
