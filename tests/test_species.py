from reelemin.extraction.species import extract_species


def test_finds_multiple_distinct_species():
    text = "Salmon and Steelhead may not be retained. Sturgeon season opens in July."
    found = extract_species(text)
    assert set(found) == {"Salmon", "Steelhead", "Sturgeon"}


def test_multiword_species_preferred_over_generic_substring():
    text = "Rainbow trout limit is two per day."
    found = extract_species(text)
    assert "Rainbow trout" in found
    assert "Trout" not in found


def test_case_insensitive_matching():
    assert extract_species("STEELHEAD fishing closed") == ["Steelhead"]


def test_no_species_returns_empty_list():
    assert extract_species("No fishing allowed in this area.") == []


def test_real_text_from_washington_extracts_known_species():
    text = (
        "Trout Sept. 16-Jan. 31 Statewide min. size/daily limit. Except: Release cutthroat trout "
        "and wild rainbow trout."
    )
    found = extract_species(text)
    assert "Cutthroat trout" in found
    assert "Rainbow trout" in found
