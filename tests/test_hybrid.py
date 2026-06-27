from reelemin.models.schemas import Chunk
from reelemin.retrieval.hybrid import hybrid_search


def _chunk(chunk_id):
    return Chunk(chunk_id=chunk_id, state="test", source_url="http://x", page=1, text=chunk_id)


class _StubIndex:
    def __init__(self, ordered_chunk_ids):
        self._results = [(_chunk(cid), 1.0) for cid in ordered_chunk_ids]

    def search(self, query, top_k):
        return self._results[:top_k]


def test_chunk_found_by_both_indexes_ranks_first():
    bm25 = _StubIndex(["a", "b", "c"])
    dense = _StubIndex(["b", "a", "d"])

    results = hybrid_search("query", bm25, dense, top_k=4)
    ids = [c.chunk_id for c, _ in results]

    # "a" and "b" both appear near the top of both lists -- either order
    # between them is fine, but both must outrank "c" and "d", which
    # each only appear in one list.
    assert set(ids[:2]) == {"a", "b"}
    assert set(ids[2:]) == {"c", "d"}


def test_empty_indexes_return_empty_results():
    bm25 = _StubIndex([])
    dense = _StubIndex([])
    assert hybrid_search("query", bm25, dense, top_k=5) == []


def test_result_only_in_one_index_still_appears():
    bm25 = _StubIndex(["a"])
    dense = _StubIndex([])
    results = hybrid_search("query", bm25, dense, top_k=5)
    assert [c.chunk_id for c, _ in results] == ["a"]
