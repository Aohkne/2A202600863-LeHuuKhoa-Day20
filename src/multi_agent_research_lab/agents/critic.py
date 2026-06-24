"""Critic agent: fact-checks the final answer and reports citation coverage."""

import re

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient

_SYSTEM_PROMPT = (
    "You are a critic reviewing a draft answer against its source notes. List any claims "
    "that are not supported by the research notes (possible hallucinations), and note any "
    "citation markers [n] that reference a source number outside the valid range. Keep the "
    "review under 150 words."
)

_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


class CriticAgent(BaseAgent):
    """Fact-checking and citation-coverage review agent."""

    name = "critic"

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self._llm_client = llm_client or LLMClient()

    def run(self, state: ResearchState) -> ResearchState:
        """Validate final answer and append findings to `state.critic_notes`."""

        if not state.final_answer:
            raise AgentExecutionError("CriticAgent requires state.final_answer")

        cited = {int(n) for n in _CITATION_PATTERN.findall(state.final_answer)}
        valid_range = set(range(1, len(state.sources) + 1))
        out_of_range = sorted(cited - valid_range)
        citation_coverage = len(cited & valid_range) / len(valid_range) if valid_range else 0.0

        user_prompt = (
            f"Research notes:\n{state.research_notes}\n\n"
            f"Final answer:\n{state.final_answer}\n\n"
            f"Citations used: {sorted(cited) or 'none'}. Out-of-range citations: "
            f"{out_of_range or 'none'}."
        )
        response = self._llm_client.complete(_SYSTEM_PROMPT, user_prompt)
        state.critic_notes = response.content

        state.agent_results.append(
            AgentResult(
                agent=AgentName.CRITIC,
                content=response.content,
                metadata={
                    "citation_coverage": citation_coverage,
                    "out_of_range_citations": out_of_range,
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                },
            )
        )
        state.add_trace_event("critic.run", {"citation_coverage": citation_coverage})
        return state
