"""Command-line entrypoint for the lab starter."""

from pathlib import Path
from typing import Annotated

import typer
import yaml
from rich.console import Console
from rich.panel import Panel

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.errors import StudentTodoError
from multi_agent_research_lab.core.schemas import ResearchQuery
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.evaluation.benchmark import run_benchmark
from multi_agent_research_lab.evaluation.report import render_markdown_report
from multi_agent_research_lab.graph.workflow import MultiAgentWorkflow
from multi_agent_research_lab.observability.logging import configure_logging
from multi_agent_research_lab.observability.tracing import configure_tracing_provider
from multi_agent_research_lab.services.llm_client import LLMClient
from multi_agent_research_lab.services.storage import LocalArtifactStore

app = typer.Typer(help="Multi-Agent Research Lab starter CLI")
console = Console()

_BASELINE_SYSTEM_PROMPT = (
    "You are a single research assistant with no tools. Answer the query directly from "
    "your own knowledge as completely and accurately as you can."
)


def _init() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    configure_tracing_provider()


def _run_baseline(query: str) -> ResearchState:
    state = ResearchState(request=ResearchQuery(query=query))
    response = LLMClient().complete(_BASELINE_SYSTEM_PROMPT, query)
    state.final_answer = response.content
    return state


def _run_multi_agent(query: str) -> ResearchState:
    state = ResearchState(request=ResearchQuery(query=query))
    return MultiAgentWorkflow().run(state)


@app.command()
def baseline(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
) -> None:
    """Run the single-agent baseline: one direct LLM call, no tools, no routing."""

    _init()
    state = _run_baseline(query)
    console.print(Panel.fit(state.final_answer or "", title="Single-Agent Baseline"))


@app.command("multi-agent")
def multi_agent(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
) -> None:
    """Run the multi-agent workflow: Supervisor + Researcher + Analyst + Writer + Critic."""

    _init()
    try:
        result = _run_multi_agent(query)
    except StudentTodoError as exc:
        console.print(Panel.fit(str(exc), title="Expected TODO", style="yellow"))
        raise typer.Exit(code=2) from exc
    console.print(result.model_dump_json(indent=2))


@app.command()
def benchmark(
    config_path: Annotated[
        str, typer.Option("--config", help="YAML file with benchmark.queries")
    ] = "configs/lab_default.yaml",
    out: Annotated[
        str, typer.Option("--out", help="Report path, relative to reports/")
    ] = "benchmark_report.md",
) -> None:
    """Run every configured query through both baseline and multi-agent, then report metrics."""

    _init()
    queries = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))["benchmark"]["queries"]
    judge = LLMClient()

    metrics = []
    for query in queries:
        _, baseline_metrics = run_benchmark("baseline", query, _run_baseline, llm_client=judge)
        metrics.append(baseline_metrics)
        _, multi_metrics = run_benchmark("multi-agent", query, _run_multi_agent, llm_client=judge)
        metrics.append(multi_metrics)

    report = render_markdown_report(metrics)
    path = LocalArtifactStore().write_text(out, report)
    console.print(Panel.fit(report, title=f"Benchmark report written to {path}"))


if __name__ == "__main__":
    app()
