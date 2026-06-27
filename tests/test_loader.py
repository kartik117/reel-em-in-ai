from reelemin.parsing.loader import load_all_pages


def test_loads_all_five_real_states():
    pages = load_all_pages()
    states = {p.state for p in pages}
    assert states == {"washington", "oregon", "california", "idaho", "montana"}
    assert len(pages) > 400


def test_every_page_has_a_real_source_url():
    pages = load_all_pages()
    assert all(p.source_url.startswith("https://") for p in pages)
