"""Researcher agent: gathers sources and writes cited research notes."""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient
from multi_agent_research_lab.services.search_client import SearchClient

_SYSTEM_PROMPT = (
    "You are a research assistant. Read the numbered sources and write concise research "
    "notes (bullet points) that answer the user's query. Cite sources inline using "
    "[n] markers that match the source numbers. Do not invent facts beyond the sources; "
    "if the sources are insufficient, say so explicitly."
)


class ResearcherAgent(BaseAgent):
    """Collects sources and creates concise research notes."""

    name = "researcher"

    def __init__(
        self, search_client: SearchClient | None = None, llm_client: LLMClient | None = None
    ) -> None:
        self._search_client = search_client or SearchClient()
        self._llm_client = llm_client or LLMClient()

    def run(self, state: ResearchState) -> ResearchState:
        """Populate `state.sources` and `state.research_notes`."""

        try:
            sources = self._search_client.search(
                state.request.query, max_results=state.request.max_sources
            )
        except Exception as exc:  # noqa: BLE001 - guardrail: degrade instead of crashing
            state.errors.append(f"researcher.search_failed: {exc}")
            sources = []

        state.sources = sources

        numbered_sources = (
            "\n".join(
                f"[{i}] {src.title} ({src.url or 'no url'})\n{src.snippet}"
                for i, src in enumerate(sources, start=1)
            )
            or "No sources were found."
        )

        user_prompt = f"Query: {state.request.query}\n\nSources:\n{numbered_sources}"
        response = self._llm_client.complete(_SYSTEM_PROMPT, user_prompt)
        state.research_notes = response.content

        state.agent_results.append(
            AgentResult(
                agent=AgentName.RESEARCHER,
                content=response.content,
                metadata={
                    "num_sources": len(sources),
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                },
            )
        )
        state.add_trace_event(
            "researcher.run", {"num_sources": len(sources), "notes_chars": len(response.content)}
        )
        return state
