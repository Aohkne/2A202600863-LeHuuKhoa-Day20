"""Benchmark report rendering."""

from collections import defaultdict

from multi_agent_research_lab.core.schemas import BenchmarkMetrics


def render_markdown_report(metrics: list[BenchmarkMetrics]) -> str:
    """Render per-run metrics plus a failure-rate/average-latency summary grouped by run_name."""

    lines = [
        "# Benchmark Report",
        "",
        "| Run | Latency (s) | Cost (USD) | Quality | Notes |",
        "|---|---:|---:|---:|---|",
    ]
    for item in metrics:
        cost = "" if item.estimated_cost_usd is None else f"{item.estimated_cost_usd:.4f}"
        quality = "" if item.quality_score is None else f"{item.quality_score:.1f}"
        lines.append(
            f"| {item.run_name} | {item.latency_seconds:.2f} | {cost} | {quality} | {item.notes} |"
        )

    by_run: dict[str, list[BenchmarkMetrics]] = defaultdict(list)
    for item in metrics:
        by_run[item.run_name].append(item)

    lines += [
        "",
        "## Summary by run",
        "",
        "| Run | Avg latency (s) | Failure rate | N |",
        "|---|---:|---:|---:|",
    ]
    for run_name, items in by_run.items():
        failures = sum(1 for i in items if i.notes.startswith("error"))
        avg_latency = sum(i.latency_seconds for i in items) / len(items)
        lines.append(
            f"| {run_name} | {avg_latency:.2f} | {failures / len(items):.0%} | {len(items)} |"
        )

    return "\n".join(lines) + "\n"
