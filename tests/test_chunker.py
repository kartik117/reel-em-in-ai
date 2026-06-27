from reelemin.models.schemas import RawPage
from reelemin.parsing.chunker import chunk_page, chunk_pages


def test_short_page_produces_one_chunk():
    page = RawPage(state="test", source_url="http://x", page=1, text="short text")
    chunks = chunk_page(page, chunk_size=800, overlap=150)
    assert len(chunks) == 1
    assert chunks[0].text == "short text"
    assert chunks[0].chunk_id == "test-p1-c0"


def test_long_page_produces_overlapping_chunks():
    text = "a" * 1000
    page = RawPage(state="test", source_url="http://x", page=1, text=text)
    chunks = chunk_page(page, chunk_size=400, overlap=100)
    assert len(chunks) > 1
    # consecutive chunk IDs are sequential
    assert [c.chunk_id for c in chunks] == [f"test-p1-c{i}" for i in range(len(chunks))]


def test_chunk_ids_are_unique_across_pages():
    pages = [
        RawPage(state="test", source_url="http://x", page=1, text="a" * 1000),
        RawPage(state="test", source_url="http://x", page=2, text="b" * 1000),
    ]
    chunks = chunk_pages(pages, chunk_size=400, overlap=100)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_empty_page_produces_no_chunks():
    page = RawPage(state="test", source_url="http://x", page=1, text="   ")
    assert chunk_page(page, chunk_size=400, overlap=100) == []
