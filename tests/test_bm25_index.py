from reelemin.models.schemas import Chunk
from reelemin.retrieval.bm25_index import Bm25Index


def _chunk(chunk_id, text):
    return Chunk(chunk_id=chunk_id, state="test", source_url="http://x", page=1, text=text)


def test_empty_index_returns_no_results():
    index = Bm25Index([])
    assert index.search("steelhead", top_k=5) == []


def test_relevant_chunk_ranks_above_irrelevant_one():
    # BM25's IDF rewards terms that are rare *relative to the corpus* --
    # with only one filler document, "steelhead" appearing in 1 of 2
    # docs isn't rare enough to score above zero and survive the
    # Bm25Index.search score > 0 filter. A few more filler documents
    # make the corpus size realistic enough for IDF to behave the way
    # it would against the real ~2,800-chunk corpus this is modeling.
    chunks = [
        _chunk("a", "steelhead bag limit is two per day in this river"),
        _chunk("b", "the weather forecast for tomorrow is sunny"),
        _chunk("c", "license fees increased this year for all anglers"),
        _chunk("d", "boat ramp closures are listed on the website"),
        _chunk("e", "park hours vary by season and location"),
    ]
    index = Bm25Index(chunks)
    results = index.search("steelhead bag limit", top_k=5)
    assert results[0][0].chunk_id == "a"


def test_zero_score_results_are_excluded():
    chunks = [_chunk("a", "completely unrelated text about birdwatching")]
    index = Bm25Index(chunks)
    assert index.search("steelhead salmon trout", top_k=5) == []


def test_get_returns_chunk_by_id():
    chunks = [_chunk("a", "some text")]
    index = Bm25Index(chunks)
    assert index.get("a").text == "some text"
    assert index.get("missing") is None
