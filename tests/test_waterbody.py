from reelemin.extraction.waterbody import extract_waterbodies


def test_finds_simple_river_name():
    assert "Columbia River" in extract_waterbodies("Fishing is closed on the Columbia River.")


def test_finds_multiple_distinct_waterbodies():
    text = "From the Snake River to the Salmon River, all species are catch and release."
    found = extract_waterbodies(text)
    assert "Snake River" in found
    assert "Salmon River" in found


def test_deduplicates_repeated_mentions():
    text = "The Columbia River is closed. The Columbia River reopens in July."
    assert extract_waterbodies(text).count("Columbia River") == 1


def test_no_waterbody_returns_empty_list():
    assert extract_waterbodies("All species are catch and release statewide.") == []


def test_real_text_finds_known_pnw_rivers():
    text = "NORTHEAST ZONE Regulations is all waters draining into the Columbia River east of the Deschutes River."
    found = extract_waterbodies(text)
    assert "Columbia River" in found
    assert "Deschutes River" in found
