"""Benchmark harness for single-agent vs multi-agent runs."""

import re
from collections.abc import Callable
from time import perf_counter

from multi_agent_research_lab.core.schemas import BenchmarkMetrics
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient

Runner = Callable[[str], ResearchState]

# NVIDIA's free-tier NIM endpoint is the documented default for this lab; cost is $0.
# Override per-model if a paid provider/model is configured.
_DEFAULT_COST_PER_1K_TOKENS = 0.0

_CITATION_PATTERN = re.compile(r"\[(\d+)\]")

_JUDGE_SYSTEM_PROMPT = (
    "You are grading the quality of an answer to a research query on a 0-10 scale "
    "(0=useless, 10=excellent: accurate, well-cited, complete). Respond with only the "
    "number."
)


def estimate_cost_usd(
    state: ResearchState, rate_per_1k_tokens: float = _DEFAULT_COST_PER_1K_TOKENS
) -> float | None:
    """Sum token usage across all agent calls and convert to an estimated cost."""

    tokens = [
        (result.metadata.get("input_tokens") or 0) + (result.metadata.get("output_tokens") or 0)
        for result in state.agent_results
    ]
    if not tokens:
        return None
    return sum(tokens) / 1000 * rate_per_1k_tokens


def citation_coverage(state: ResearchState) -> float | None:
    """Fraction of available sources that are actually cited in the final answer."""

    if not state.final_answer or not state.sources:
        return None
    cited = {int(n) for n in _CITATION_PATTERN.findall(state.final_answer)}
    valid = {i for i in cited if 1 <= i <= len(state.sources)}
    return len(valid) / len(state.sources)


def score_quality(query: str, answer: str, llm_client: LLMClient) -> float | None:
    """LLM-as-judge quality proxy (0-10). Intended as a stand-in for human peer review."""

    response = llm_client.complete(_JUDGE_SYSTEM_PROMPT, f"Query: {query}\n\nAnswer:\n{answer}")
    match = re.search(r"\d+(\.\d+)?", response.content)
    if not match:
        return None
    return max(0.0, min(10.0, float(match.group())))


def run_benchmark(
    run_name: str,
    query: str,
    runner: Runner,
    llm_client: LLMClient | None = None,
) -> tuple[ResearchState | None, BenchmarkMetrics]:
    """Run `runner(query)`, measuring latency/cost/citation coverage and quality.

    Failures are caught so one bad query doesn't abort a whole benchmark sweep; they show
    up as `quality_score=None` and a `notes` field describing the error.
    """

    started = perf_counter()
    try:
        state = runner(query)
    except Exception as exc:  # noqa: BLE001 - benchmark guardrail: record, don't crash the sweep
        latency = perf_counter() - started
        return None, BenchmarkMetrics(
            run_name=run_name, latency_seconds=latency, notes=f"error: {exc}"
        )
    latency = perf_counter() - started

    quality_score = None
    if llm_client is not None and state.final_answer:
        try:
            quality_score = score_quality(query, state.final_answer, llm_client)
        except Exception as exc:  # noqa: BLE001 - quality scoring is best-effort
            return state, BenchmarkMetrics(
                run_name=run_name,
                latency_seconds=latency,
                estimated_cost_usd=estimate_cost_usd(state),
                notes=f"quality_score_failed: {exc}",
            )

    coverage = citation_coverage(state)
    notes = f"citation_coverage={coverage:.2f}" if coverage is not None else ""
    metrics = BenchmarkMetrics(
        run_name=run_name,
        latency_seconds=latency,
        estimated_cost_usd=estimate_cost_usd(state),
        quality_score=quality_score,
        notes=notes,
    )
    return state, metrics
