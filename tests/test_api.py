import reelemin.services.api.main as api_main
from fastapi.testclient import TestClient


class _FakeDenseIndex:
    def __init__(self, *_args, **_kwargs):
        pass

    def search(self, query, top_k):
        return []


class _FakeGraphClient:
    def __init__(self, *_args, **_kwargs):
        pass

    def query_chunk_ids(self, state, species, waterbody, limit):
        return []

    def close(self):
        pass


def _client(monkeypatch):
    # The real lifespan connects to Chroma (HttpClient) and Neo4j
    # (GraphDatabase.driver) -- neither exists in the test environment,
    # so both get swapped for fakes scoped to this test. BM25 still
    # loads the real committed regulation data (fast, no I/O dependency
    # to fake).
    monkeypatch.setattr(api_main, "DenseIndex", _FakeDenseIndex)
    monkeypatch.setattr(api_main, "GraphClient", _FakeGraphClient)
    monkeypatch.setattr(api_main.chromadb, "HttpClient", lambda *a, **k: None)
    monkeypatch.setattr(api_main.GraphDatabase, "driver", lambda *a, **k: None)
    return TestClient(api_main.app)


def test_health(monkeypatch):
    with _client(monkeypatch) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_states_lists_all_five_real_states(monkeypatch):
    with _client(monkeypatch) as client:
        response = client.get("/states")
        assert response.status_code == 200
        body = response.json()
        assert set(body["states"]) == {"washington", "oregon", "california", "idaho", "montana"}
        assert len(body["top_species"]) > 0


def test_ask_returns_an_answer_with_citations(monkeypatch):
    with _client(monkeypatch) as client:
        response = client.post("/ask", json={"query": "What is the bag limit for steelhead?"})
        assert response.status_code == 200
        body = response.json()
        assert "answer" in body
        assert isinstance(body["citations"], list)
        assert body["llm_synthesized"] is False  # no API key configured in tests
