"""Analyst agent: turns research notes into structured insights."""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient

_SYSTEM_PROMPT = (
    "You are an analyst. Given research notes, extract the key claims, point out any "
    "conflicting viewpoints between sources, and explicitly flag claims with weak or "
    "missing evidence. Keep citation markers like [n] intact when you reference a claim. "
    "Structure your answer with the headings: Key Claims, Conflicting Viewpoints, "
    "Weak Evidence."
)


class AnalystAgent(BaseAgent):
    """Turns research notes into structured insights."""

    name = "analyst"

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self._llm_client = llm_client or LLMClient()

    def run(self, state: ResearchState) -> ResearchState:
        """Populate `state.analysis_notes`."""

        if not state.research_notes:
            raise AgentExecutionError("AnalystAgent requires state.research_notes")

        user_prompt = f"Query: {state.request.query}\n\nResearch notes:\n{state.research_notes}"
        response = self._llm_client.complete(_SYSTEM_PROMPT, user_prompt)
        state.analysis_notes = response.content

        state.agent_results.append(
            AgentResult(
                agent=AgentName.ANALYST,
                content=response.content,
                metadata={
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                },
            )
        )
        state.add_trace_event("analyst.run", {"notes_chars": len(response.content)})
        return state
