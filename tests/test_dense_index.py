import chromadb
import pytest

from reelemin.models.schemas import Chunk
from reelemin.retrieval.dense_index import DenseIndex


def _chunk(chunk_id, text, species=None, waterbodies=None):
    return Chunk(
        chunk_id=chunk_id,
        state="test",
        source_url="http://x",
        page=1,
        text=text,
        species=species or [],
        waterbodies=waterbodies or [],
    )


@pytest.fixture
def index():
    client = chromadb.Client()
    return DenseIndex(client, "test_collection")


def test_empty_index_returns_no_results(index):
    assert index.search("anything", top_k=5) == []


def test_semantically_similar_chunk_is_retrieved(index):
    index.add_chunks(
        [
            _chunk("a", "Steelhead fishing is closed on the Columbia River in winter."),
            _chunk("b", "The price of gasoline rose three cents this week."),
        ]
    )
    results = index.search("Can I fish for steelhead on the Columbia River?", top_k=2)
    assert results[0][0].chunk_id == "a"


def test_metadata_round_trips_through_chroma(index):
    index.add_chunks([_chunk("a", "salmon regulations", species=["Salmon"], waterbodies=["Snake River"])])
    results = index.search("salmon", top_k=1)
    chunk, _score = results[0]
    assert chunk.species == ["Salmon"]
    assert chunk.waterbodies == ["Snake River"]
    assert chunk.state == "test"
