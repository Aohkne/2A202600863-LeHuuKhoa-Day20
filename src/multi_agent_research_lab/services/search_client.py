"""Search client abstraction for ResearcherAgent."""

import json
import logging
import urllib.error
import urllib.request

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.schemas import SourceDocument

logger = logging.getLogger(__name__)

_TAVILY_URL = "https://api.tavily.com/search"


class SearchClient:
    """Provider-agnostic search client.

    Uses Tavily when `TAVILY_API_KEY` is configured. Otherwise falls back to a
    deterministic local mock so the pipeline keeps working without external
    network access (useful offline or during the lab session).
    """

    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = api_key if api_key is not None else get_settings().tavily_api_key

    def search(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        """Search for documents relevant to a query, with a local fallback on failure."""

        if self._api_key:
            try:
                return self._search_tavily(query, max_results)
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
                logger.warning("Tavily search failed (%s); falling back to local mock", exc)

        return self._search_mock(query, max_results)

    def _search_tavily(self, query: str, max_results: int) -> list[SourceDocument]:
        payload = json.dumps(
            {"api_key": self._api_key, "query": query, "max_results": max_results}
        ).encode("utf-8")
        request = urllib.request.Request(
            _TAVILY_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            body = json.loads(response.read().decode("utf-8"))

        return [
            SourceDocument(
                title=item.get("title") or item["url"],
                url=item.get("url"),
                snippet=item.get("content", ""),
                metadata={"score": item.get("score")},
            )
            for item in body.get("results", [])[:max_results]
        ]

    def _search_mock(self, query: str, max_results: int) -> list[SourceDocument]:
        """Deterministic offline source list so agents downstream have something to cite."""

        return [
            SourceDocument(
                title=f"Mock source {i} for '{query}'",
                url=f"https://example.invalid/mock-source/{i}",
                snippet=(
                    f"Placeholder summary #{i} about '{query}'. Configure TAVILY_API_KEY for "
                    "real web results."
                ),
                metadata={"mock": True},
            )
            for i in range(1, max_results + 1)
        ]
