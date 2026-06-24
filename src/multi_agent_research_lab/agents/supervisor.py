"""Supervisor / router.

The router is deliberately deterministic (no LLM call) rather than LLM-driven: the
decision only depends on which fields of `ResearchState` are already populated, so it
stays cheap, debuggable, and trivially unit-testable.
"""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.state import ResearchState

DONE = "done"


class SupervisorAgent(BaseAgent):
    """Decides which worker should run next and when to stop."""

    name = "supervisor"

    def __init__(self, max_iterations: int | None = None) -> None:
        self._max_iterations = max_iterations or get_settings().max_iterations

    def run(self, state: ResearchState) -> ResearchState:
        """Append the next route to `state.route_history` and return the updated state."""

        route = self._decide(state)
        state.record_route(route)
        state.add_trace_event("supervisor.decision", {"route": route, "iteration": state.iteration})
        return state

    def _decide(self, state: ResearchState) -> str:
        if state.iteration >= self._max_iterations:
            if not state.final_answer:
                state.errors.append(
                    f"supervisor.max_iterations_reached: stopped after {state.iteration} steps"
                )
            return DONE

        if not state.sources or not state.research_notes:
            return "researcher"
        if not state.analysis_notes:
            return "analyst"
        if not state.final_answer:
            return "writer"
        if not state.critic_notes:
            return "critic"
        return DONE
