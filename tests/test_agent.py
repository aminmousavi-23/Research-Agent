import pytest
from langchain_core.messages import AIMessage

from research_agent.application.agent import ResearchAgent
from research_agent.application.tools import RunMetrics, WikipediaToolFactory
from research_agent.domain.models import (
    EvidenceAssessment,
    EvidenceStatus,
    ResearchReport,
    ResearchRequest,
    ResearchStatus,
    SearchResponse,
    SearchResult,
    UncertaintyDecision,
)
from research_agent.domain.policies import (
    ResearchRunLimits,
    RetryPolicy,
    SelfCorrectionPolicy,
    UncertaintyPolicy,
)
from tests.conftest import ScriptedChatModel


class StaticSearch:
    async def search(self, query: str, *, limit: int) -> SearchResponse:
        return SearchResponse(
            query=query,
            results=[
                SearchResult(
                    source_id="wikipedia:en:9",
                    title="Rain gardens",
                    url="https://en.wikipedia.org/wiki/Rain_garden",
                    snippet="Rain gardens reduce runoff.",
                )
            ],
        )


def answer(
    *, decision: str = "answer", status: str = "sufficient", queries: list[str] | None = None
) -> dict:
    return ResearchReport(
        status=ResearchStatus.COMPLETED
        if decision in {"answer", "qualify", "retrieve_more"}
        else ResearchStatus.INCOMPLETE,
        summary="Rain gardens can reduce runoff.",
        findings=[],
        sources=[],
        limitations=[],
        uncertainty=EvidenceAssessment(
            status=EvidenceStatus(status),
            decision=UncertaintyDecision(decision),
            rationale="The source set was assessed.",
            suggested_queries=queries or [],
        ),
    ).model_dump(mode="json")


def structured(report: dict, call_id: str = "report") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "ResearchReport", "args": report, "id": call_id, "type": "tool_call"}],
    )


def search_call(query: str = "rain garden") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "search", "args": {"query": query}, "id": "search_call", "type": "tool_call"}
        ],
    )


async def make_agent(
    model: ScriptedChatModel,
    *,
    limits: ResearchRunLimits | None = None,
    uncertainty: UncertaintyPolicy | None = None,
):
    actual_limits = limits or ResearchRunLimits()
    metrics = RunMetrics()
    tool = WikipediaToolFactory(
        StaticSearch(), actual_limits, metrics, RetryPolicy(max_retries=0, initial_delay_seconds=0)
    ).build()
    agent = ResearchAgent(model, [tool], uncertainty_policy=uncertainty)
    report = await agent.run(
        ResearchRequest(question="How do rain gardens work?"), actual_limits, metrics
    )
    return report, metrics


async def test_langchain_react_agent_executes_tool_and_returns_structured_report() -> None:
    model = ScriptedChatModel([search_call(), structured(answer())])
    report, metrics = await make_agent(model)
    assert report.status == ResearchStatus.COMPLETED
    assert metrics.search_call_count == 1
    assert metrics.source_count == 1
    assert metrics.iteration_count == 2
    assert metrics.stop_reason == "final_response"


async def test_abstain_clears_findings_and_marks_incomplete() -> None:
    payload = answer(decision="abstain", status="missing")
    payload["findings"] = [{"statement": "Unsupported", "citations": []}]
    report, metrics = await make_agent(ScriptedChatModel([structured(payload)]))
    assert report.status == ResearchStatus.INCOMPLETE
    assert report.findings == []
    assert metrics.stop_reason == "abstained"


async def test_retrieve_more_uses_another_bounded_agent_turn() -> None:
    model = ScriptedChatModel(
        [
            structured(
                answer(
                    decision="retrieve_more",
                    status="insufficient",
                    queries=["official rain garden guidance"],
                )
            ),
            search_call("official rain garden guidance"),
            structured(answer()),
        ]
    )
    report, metrics = await make_agent(model, limits=ResearchRunLimits(max_iterations=4))
    assert report.status == ResearchStatus.COMPLETED
    assert metrics.uncertainty_retrieval_count == 1
    assert metrics.search_call_count == 1
    assert metrics.iteration_count == 3


async def test_retrieve_more_abstains_when_no_search_tool_is_registered() -> None:
    model = ScriptedChatModel(
        [structured(answer(decision="retrieve_more", status="missing", queries=["more data"]))]
    )
    metrics = RunMetrics()
    agent = ResearchAgent(model, [])
    report = await agent.run(
        ResearchRequest(question="How do rain gardens work?"), ResearchRunLimits(), metrics
    )
    assert report.uncertainty.decision == UncertaintyDecision.ABSTAIN
    assert report.findings == []
    assert metrics.stop_reason == "retrieval_unavailable"


async def test_tool_registration_rejects_duplicate_names() -> None:
    tool_a = WikipediaToolFactory(StaticSearch(), ResearchRunLimits(), RunMetrics()).build()
    with pytest.raises(ValueError, match="unique"):
        ResearchAgent(ScriptedChatModel([]), [tool_a, tool_a])


async def test_invalid_structured_response_is_corrected_within_policy() -> None:
    invalid = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "ResearchReport",
                "args": {"status": "completed"},
                "id": "bad-report",
                "type": "tool_call",
            }
        ],
    )
    model = ScriptedChatModel([invalid, structured(answer())])
    report, metrics = await make_agent(model)
    assert report.status == ResearchStatus.COMPLETED
    assert metrics.correction_attempt_count == 1
    assert metrics.correction_succeeded is True


async def test_invalid_structured_response_stops_when_correction_disabled() -> None:
    invalid = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "ResearchReport",
                "args": {"status": "completed"},
                "id": "bad-report",
                "type": "tool_call",
            }
        ],
    )
    model = ScriptedChatModel([invalid])
    metrics = RunMetrics()
    agent = ResearchAgent(model, [], self_correction_policy=SelfCorrectionPolicy(max_attempts=0))
    report = await agent.run(
        ResearchRequest(question="How do rain gardens work?"), ResearchRunLimits(), metrics
    )
    assert report.status == ResearchStatus.INCOMPLETE
    assert metrics.stop_reason == "correction_exhausted"


async def test_final_model_call_does_not_execute_an_unobservable_tool() -> None:
    model = ScriptedChatModel([search_call()])
    report, metrics = await make_agent(model, limits=ResearchRunLimits(max_iterations=1))
    assert report.status == ResearchStatus.INCOMPLETE
    assert metrics.iteration_count == 1
    assert metrics.search_call_count == 0


async def test_invalid_search_arguments_consume_search_call_budget() -> None:
    invalid_search = AIMessage(
        content="",
        tool_calls=[
            {"name": "search", "args": {"query": "x"}, "id": "invalid-search", "type": "tool_call"}
        ],
    )
    model = ScriptedChatModel(
        [
            invalid_search,
            structured(
                answer(
                    decision="retrieve_more",
                    status="missing",
                    queries=["more evidence"],
                )
            ),
        ]
    )
    report, metrics = await make_agent(
        model,
        limits=ResearchRunLimits(max_iterations=3, max_search_calls=1),
    )
    assert report.uncertainty.decision == UncertaintyDecision.ABSTAIN
    assert metrics.search_call_count == 1
    assert metrics.tool_attempt_count == 0
    assert metrics.stop_reason == "retrieval_budget_exhausted"
