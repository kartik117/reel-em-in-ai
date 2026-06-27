import pytest

from reelemin.models.schemas import Chunk
from reelemin.qa import llm as llm_module
from reelemin.qa.answer import answer_query


@pytest.fixture(autouse=True)
def _reset_llm_client():
    llm_module.reset_for_test()
    yield
    llm_module.reset_for_test()


def _chunk(chunk_id, text, state="washington"):
    return Chunk(chunk_id=chunk_id, state=state, source_url="http://x", page=1, text=text)


class _StubBm25:
    def __init__(self, chunks):
        self._by_id = {c.chunk_id: c for c in chunks}

    def search(self, query, top_k):
        return [(c, 1.0) for c in self._by_id.values()][:top_k]

    def get(self, chunk_id):
        return self._by_id.get(chunk_id)


class _StubDense:
    def search(self, query, top_k):
        return []


class _FakeGraph:
    def __init__(self, mapping):
        # mapping: (species, waterbody) -> [chunk_id, ...]
        self._mapping = mapping

    def query_chunk_ids(self, state, species, waterbody, limit):
        return self._mapping.get((species, waterbody), [])[:limit]


def test_no_results_gives_a_clear_no_match_message(monkeypatch):
    monkeypatch.setattr(llm_module.settings, "google_api_key", "")
    bm25 = _StubBm25([])
    answer = answer_query("anything", bm25, _StubDense(), graph=None)
    assert "No matching regulation text" in answer.answer
    assert answer.citations == []
    assert answer.llm_synthesized is False


def test_extractive_answer_includes_retrieved_chunk_text(monkeypatch):
    monkeypatch.setattr(llm_module.settings, "google_api_key", "")
    bm25 = _StubBm25([_chunk("a", "Steelhead bag limit is two per day on the Columbia River.")])
    answer = answer_query("steelhead limit", bm25, _StubDense(), graph=None)

    assert "Steelhead bag limit" in answer.answer
    assert answer.citations[0].chunk_id == "a"
    assert answer.llm_synthesized is False


def test_graph_augmentation_pulls_in_a_chunk_not_found_by_hybrid_search(monkeypatch):
    monkeypatch.setattr(llm_module.settings, "google_api_key", "")
    hybrid_chunk = _chunk("a", "unrelated hybrid hit")
    graph_chunk = _chunk("b", "Steelhead season opens March 1 on the Columbia River.")

    bm25 = _StubBm25([hybrid_chunk, graph_chunk])
    graph = _FakeGraph({("Steelhead", "Columbia River"): ["b"]})

    answer = answer_query("What is the Steelhead season on the Columbia River?", bm25, _StubDense(), graph=graph)

    cited_ids = {c.chunk_id for c in answer.citations}
    assert "b" in cited_ids


def test_graph_hit_already_in_hybrid_results_is_not_duplicated(monkeypatch):
    monkeypatch.setattr(llm_module.settings, "google_api_key", "")
    chunk = _chunk("a", "Steelhead season on the Columbia River.")
    bm25 = _StubBm25([chunk])
    graph = _FakeGraph({("Steelhead", "Columbia River"): ["a"]})

    answer = answer_query("Steelhead Columbia River season?", bm25, _StubDense(), graph=graph)

    assert [c.chunk_id for c in answer.citations].count("a") == 1
