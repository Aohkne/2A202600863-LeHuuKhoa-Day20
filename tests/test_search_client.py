from multi_agent_research_lab.services.search_client import SearchClient


def test_mock_search_used_without_api_key() -> None:
    client = SearchClient(api_key=None)
    results = client.search("multi-agent systems", max_results=3)
    assert len(results) == 3
    assert all(r.metadata.get("mock") for r in results)
