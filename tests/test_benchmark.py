from multi_agent_research_lab.core.schemas import (
    AgentName,
    AgentResult,
    ResearchQuery,
    SourceDocument,
)
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.evaluation.benchmark import (
    citation_coverage,
    estimate_cost_usd,
    run_benchmark,
)
from tests.fakes import FakeLLMClient


def _state_with_answer() -> ResearchState:
    state = ResearchState(request=ResearchQuery(query="query"))
    state.sources = [
        SourceDocument(title="a", snippet="s"),
        SourceDocument(title="b", snippet="s"),
    ]
    state.final_answer = "claims [1] only"
    state.agent_results = [
        AgentResult(
            agent=AgentName.WRITER, content="x", metadata={"input_tokens": 100, "output_tokens": 50}
        )
    ]
    return state


def test_citation_coverage_counts_unique_in_range_markers() -> None:
    assert citation_coverage(_state_with_answer()) == 0.5


def test_estimate_cost_sums_tokens() -> None:
    cost = estimate_cost_usd(_state_with_answer(), rate_per_1k_tokens=2.0)
    assert cost == (150 / 1000) * 2.0


def test_run_benchmark_catches_runner_failure() -> None:
    def _failing_runner(query: str) -> ResearchState:
        raise RuntimeError("boom")

    state, metrics = run_benchmark("bad-run", "q", _failing_runner)
    assert state is None
    assert metrics.notes.startswith("error")


def test_run_benchmark_scores_quality_with_judge() -> None:
    def _runner(query: str) -> ResearchState:
        return _state_with_answer()

    judge = FakeLLMClient(content="7")
    _, metrics = run_benchmark("ok-run", "q", _runner, llm_client=judge)
    assert metrics.quality_score == 7.0
