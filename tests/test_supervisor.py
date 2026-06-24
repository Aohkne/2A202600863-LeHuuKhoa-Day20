from multi_agent_research_lab.agents.supervisor import DONE, SupervisorAgent
from multi_agent_research_lab.core.schemas import ResearchQuery, SourceDocument
from multi_agent_research_lab.core.state import ResearchState


def _state() -> ResearchState:
    return ResearchState(request=ResearchQuery(query="Explain multi-agent systems"))


def test_routes_to_researcher_when_no_notes() -> None:
    state = SupervisorAgent().run(_state())
    assert state.route_history == ["researcher"]
    assert state.iteration == 1


def test_routes_to_analyst_after_research() -> None:
    state = _state()
    state.sources = [SourceDocument(title="t", snippet="s")]
    state.research_notes = "notes"
    state = SupervisorAgent().run(state)
    assert state.route_history == ["analyst"]


def test_routes_to_writer_after_analysis() -> None:
    state = _state()
    state.sources = [SourceDocument(title="t", snippet="s")]
    state.research_notes = "notes"
    state.analysis_notes = "analysis"
    state = SupervisorAgent().run(state)
    assert state.route_history == ["writer"]


def test_routes_to_critic_after_final_answer() -> None:
    state = _state()
    state.sources = [SourceDocument(title="t", snippet="s")]
    state.research_notes = "notes"
    state.analysis_notes = "analysis"
    state.final_answer = "answer"
    state = SupervisorAgent().run(state)
    assert state.route_history == ["critic"]


def test_routes_to_done_once_complete() -> None:
    state = _state()
    state.sources = [SourceDocument(title="t", snippet="s")]
    state.research_notes = "notes"
    state.analysis_notes = "analysis"
    state.final_answer = "answer"
    state.critic_notes = "critic"
    state = SupervisorAgent().run(state)
    assert state.route_history == [DONE]


def test_enforces_max_iterations() -> None:
    state = _state()
    state.iteration = 2
    state = SupervisorAgent(max_iterations=2).run(state)
    assert state.route_history == [DONE]
    assert state.errors
