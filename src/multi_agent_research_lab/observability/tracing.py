"""Tracing hooks.

`trace_span` always records a local span (used to build `ResearchState.trace`).
`configure_tracing_provider` additionally wires up LangSmith, which auto-instruments
every LangGraph node run, when `LANGSMITH_API_KEY` is configured.
"""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import Any

from multi_agent_research_lab.core.config import get_settings


@contextmanager
def trace_span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
    """Minimal local span context used to populate `ResearchState.trace`."""

    started = perf_counter()
    span: dict[str, Any] = {"name": name, "attributes": attributes or {}, "duration_seconds": None}
    try:
        yield span
    finally:
        span["duration_seconds"] = perf_counter() - started


def configure_tracing_provider() -> bool:
    """Enable LangSmith tracing for the LangGraph workflow if a key is configured.

    LangChain/LangGraph auto-instrument every run when these env vars are set, so no
    explicit span code is needed in the graph itself. Returns whether tracing was enabled.
    """

    settings = get_settings()
    if not settings.langsmith_api_key:
        return False

    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = settings.langsmith_api_key
    os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project
    return True
