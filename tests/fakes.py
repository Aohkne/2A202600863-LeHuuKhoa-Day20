"""Shared test doubles so agent/workflow tests don't need a real LLM API key or network."""

from multi_agent_research_lab.core.schemas import SourceDocument
from multi_agent_research_lab.services.llm_client import LLMResponse


class FakeLLMClient:
    """Returns a fixed or templated response instead of calling a real provider."""

    def __init__(self, content: str = "fake response [1]") -> None:
        self.content = content
        self.calls: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.calls.append((system_prompt, user_prompt))
        return LLMResponse(content=self.content, input_tokens=10, output_tokens=5)


class FakeSearchClient:
    def __init__(self, num_results: int = 2) -> None:
        self.num_results = num_results

    def search(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        n = min(self.num_results, max_results)
        return [
            SourceDocument(title=f"source {i}", url=f"https://example.invalid/{i}", snippet="s")
            for i in range(1, n + 1)
        ]
