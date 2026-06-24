"""LangGraph workflow wiring Supervisor + Researcher + Analyst + Writer + Critic."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import TypedDict, cast

from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from multi_agent_research_lab.agents.analyst import AnalystAgent
from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.agents.critic import CriticAgent
from multi_agent_research_lab.agents.researcher import ResearcherAgent
from multi_agent_research_lab.agents.supervisor import DONE, SupervisorAgent
from multi_agent_research_lab.agents.writer import WriterAgent
from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import trace_span

_WORKER_ROUTES = ("researcher", "analyst", "writer", "critic")


class GraphState(TypedDict):
    research: ResearchState


class MultiAgentWorkflow:
    """Builds and runs the multi-agent graph.

    Keep orchestration here; keep agent internals in `agents/`.
    """

    def __init__(
        self,
        supervisor: SupervisorAgent | None = None,
        workers: dict[str, BaseAgent] | None = None,
    ) -> None:
        settings = get_settings()
        self._timeout_seconds = settings.timeout_seconds
        self._supervisor = supervisor or SupervisorAgent(max_iterations=settings.max_iterations)
        self._workers: dict[str, BaseAgent] = workers or {
            "researcher": ResearcherAgent(),
            "analyst": AnalystAgent(),
            "writer": WriterAgent(),
            "critic": CriticAgent(),
        }
        self._graph = self.build()

    def build(self) -> CompiledStateGraph[GraphState, None, GraphState, GraphState]:
        """Create the LangGraph graph: supervisor fans out to workers and loops back."""

        graph = StateGraph(GraphState)
        graph.add_node("supervisor", self._supervisor_node)  # type: ignore[call-overload]
        for route in _WORKER_ROUTES:
            graph.add_node(route, self._worker_node(route))  # type: ignore[call-overload]
            graph.add_edge(route, "supervisor")

        graph.set_entry_point("supervisor")
        graph.add_conditional_edges(
            "supervisor",
            self._next_route,
            {**{route: route for route in _WORKER_ROUTES}, DONE: END},
        )
        return graph.compile()

    def _supervisor_node(self, graph_state: GraphState) -> GraphState:
        with trace_span("supervisor") as span:
            state = self._supervisor.run(graph_state["research"])
            span["attributes"]["route"] = state.route_history[-1]
        return {"research": state}

    def _worker_node(self, route: str) -> Callable[[GraphState], GraphState]:
        agent = self._workers[route]

        def _node(graph_state: GraphState) -> GraphState:
            with trace_span(route):
                state = agent.run(graph_state["research"])
            return {"research": state}

        return _node

    @staticmethod
    def _next_route(graph_state: GraphState) -> str:
        history = graph_state["research"].route_history
        return history[-1] if history else DONE

    def run(self, state: ResearchState) -> ResearchState:
        """Execute the graph and return final state, enforcing a wall-clock timeout."""

        def _invoke() -> ResearchState:
            result = self._graph.invoke({"research": state})
            return cast(ResearchState, result["research"])

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_invoke)
            try:
                return future.result(timeout=self._timeout_seconds)
            except FutureTimeoutError as exc:
                raise AgentExecutionError(
                    f"workflow exceeded timeout_seconds={self._timeout_seconds}"
                ) from exc
