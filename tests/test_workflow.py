from multi_agent_research_lab.agents.analyst import AnalystAgent
from multi_agent_research_lab.agents.critic import CriticAgent
from multi_agent_research_lab.agents.researcher import ResearcherAgent
from multi_agent_research_lab.agents.supervisor import SupervisorAgent
from multi_agent_research_lab.agents.writer import WriterAgent
from multi_agent_research_lab.core.schemas import ResearchQuery
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.graph.workflow import MultiAgentWorkflow
from tests.fakes import FakeLLMClient, FakeSearchClient


def _fake_workflow(max_iterations: int = 6) -> MultiAgentWorkflow:
    workers = {
        "researcher": ResearcherAgent(
            search_client=FakeSearchClient(num_results=2),
            llm_client=FakeLLMClient(content="research notes [1]"),
        ),
        "analyst": AnalystAgent(llm_client=FakeLLMClient(content="analysis")),
        "writer": WriterAgent(llm_client=FakeLLMClient(content="final answer [1]")),
        "critic": CriticAgent(llm_client=FakeLLMClient(content="critic review")),
    }
    supervisor = SupervisorAgent(max_iterations=max_iterations)
    return MultiAgentWorkflow(supervisor=supervisor, workers=workers)


def test_workflow_runs_full_pipeline_to_completion() -> None:
    state = ResearchState(request=ResearchQuery(query="Explain multi-agent systems"))
    result = _fake_workflow().run(state)

    assert result.research_notes == "research notes [1]"
    assert result.analysis_notes == "analysis"
    assert result.final_answer == "final answer [1]"
    assert result.critic_notes == "critic review"
    assert result.route_history == ["researcher", "analyst", "writer", "critic", "done"]


def test_workflow_stops_at_max_iterations() -> None:
    state = ResearchState(request=ResearchQuery(query="Explain multi-agent systems"))
    result = _fake_workflow(max_iterations=2).run(state)

    assert result.route_history == ["researcher", "analyst", "done"]
    assert result.errors
