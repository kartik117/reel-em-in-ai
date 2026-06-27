from __future__ import annotations

from neo4j import Driver

from reelemin.models.schemas import Chunk

_WRITE_CHUNKS_QUERY = """
UNWIND $rows AS row
MERGE (s:State {name: row.state})
MERGE (c:Chunk {id: row.chunk_id})
SET c.text = row.text, c.page = row.page, c.source_url = row.source_url
MERGE (c)-[:BELONGS_TO]->(s)
WITH c, row
UNWIND row.species AS species_name
MERGE (sp:Species {name: species_name})
MERGE (c)-[:MENTIONS_SPECIES]->(sp)
WITH c, row
UNWIND row.waterbodies AS waterbody_name
MERGE (w:WaterBody {name: waterbody_name})
MERGE (c)-[:MENTIONS_WATERBODY]->(w)
"""

_QUERY_CHUNK_IDS = """
MATCH (c:Chunk)
WHERE ($state IS NULL OR (c)-[:BELONGS_TO]->(:State {name: $state}))
  AND ($species IS NULL OR (c)-[:MENTIONS_SPECIES]->(:Species {name: $species}))
  AND ($waterbody IS NULL OR (c)-[:MENTIONS_WATERBODY]->(:WaterBody {name: $waterbody}))
RETURN c.id AS chunk_id
LIMIT $limit
"""


class GraphClient:
    def __init__(self, driver: Driver) -> None:
        self._driver = driver

    def write_chunks(self, chunks: list[Chunk], batch_size: int = 200) -> None:
        with self._driver.session() as session:
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i : i + batch_size]
                rows = [
                    {
                        "chunk_id": c.chunk_id,
                        "state": c.state,
                        "page": c.page,
                        "source_url": c.source_url,
                        "text": c.text,
                        "species": c.species,
                        "waterbodies": c.waterbodies,
                    }
                    for c in batch
                ]
                session.run(_WRITE_CHUNKS_QUERY, rows=rows)

    def query_chunk_ids(
        self,
        state: str | None = None,
        species: str | None = None,
        waterbody: str | None = None,
        limit: int = 10,
    ) -> list[str]:
        with self._driver.session() as session:
            result = session.run(
                _QUERY_CHUNK_IDS, state=state, species=species, waterbody=waterbody, limit=limit
            )
            return [record["chunk_id"] for record in result]

    def close(self) -> None:
        self._driver.close()
