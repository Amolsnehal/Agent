from scout.graph import broaden_search, enough_postings


def test_search_retry_uses_next_variant_and_stops_after_two_retries():
    state = {
        "plan": {"title_variants": ["Staff Engineer", "Software Engineer", "Engineer"], "target_postings": 50},
        "search_attempts": 2,
        "postings": [],
    }
    assert broaden_search(state)["current_title_variant"] == "Engineer"
    assert enough_postings(state) == "search_again"
    assert enough_postings({**state, "search_attempts": 3}) == "analyse"