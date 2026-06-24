import pytest

from multi_agent_research_lab.agents.analyst import AnalystAgent
from multi_agent_research_lab.agents.critic import CriticAgent
from multi_agent_research_lab.agents.researcher import ResearcherAgent
from multi_agent_research_lab.agents.writer import WriterAgent
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.schemas import ResearchQuery
from multi_agent_research_lab.core.state import ResearchState
from tests.fakes import FakeLLMClient, FakeSearchClient


def _state() -> ResearchState:
    return ResearchState(request=ResearchQuery(query="Explain multi-agent systems"))


def test_researcher_populates_sources_and_notes() -> None:
    llm = FakeLLMClient(content="research notes [1]")
    agent = ResearcherAgent(search_client=FakeSearchClient(num_results=2), llm_client=llm)
    state = agent.run(_state())
    assert len(state.sources) == 2
    assert state.research_notes == "research notes [1]"
    assert state.agent_results[0].agent == "researcher"


def test_analyst_requires_research_notes() -> None:
    with pytest.raises(AgentExecutionError):
        AnalystAgent(llm_client=FakeLLMClient()).run(_state())


def test_analyst_populates_analysis_notes() -> None:
    state = _state()
    state.research_notes = "notes"
    agent = AnalystAgent(llm_client=FakeLLMClient(content="analysis"))
    state = agent.run(state)
    assert state.analysis_notes == "analysis"


def test_writer_requires_analysis_notes() -> None:
    with pytest.raises(AgentExecutionError):
        WriterAgent(llm_client=FakeLLMClient()).run(_state())


def test_writer_populates_final_answer() -> None:
    state = _state()
    state.research_notes = "notes"
    state.analysis_notes = "analysis"
    agent = WriterAgent(llm_client=FakeLLMClient(content="final answer [1]"))
    state = agent.run(state)
    assert state.final_answer == "final answer [1]"


def test_critic_requires_final_answer() -> None:
    with pytest.raises(AgentExecutionError):
        CriticAgent(llm_client=FakeLLMClient()).run(_state())


def test_critic_computes_citation_coverage() -> None:
    state = _state()
    state.sources = FakeSearchClient(num_results=2).search("q")
    state.research_notes = "notes"
    state.final_answer = "answer citing [1]"
    agent = CriticAgent(llm_client=FakeLLMClient(content="looks fine"))
    state = agent.run(state)
    assert state.critic_notes == "looks fine"
    assert state.agent_results[-1].metadata["citation_coverage"] == 0.5
