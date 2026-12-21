"""Offline integration tests for the complete orchestrated research loop."""

import asyncio
import json
from collections import deque
from unittest import IsolatedAsyncioTestCase

from research_agent.application.agent import ResearchAgent
from research_agent.application.orchestrator import ResearchOrchestrator
from research_agent.application.policies import ResearchRunLimits, RetryPolicy
from research_agent.application.tools import ToolDispatcher
from research_agent.domain.contracts import LLMProvider, SearchProvider
from research_agent.domain.llm import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMRole,
    ToolCall,
)
from research_agent.domain.models import (
    ResearchReport,
    ResearchRequest,
    ResearchStatus,
    SearchResponse,
    SearchResult,
    UncertaintyDecision,
)
from research_agent.infrastructure.researcher.search_tool import SearchTool


class ScriptedLLM:
    def __init__(self, *turns: LLMMessage) -> None:
        self.turns = deque(turns)
        self.requests: list[LLMRequest] = []

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request.model_copy(deep=True))
        if not self.turns:
            raise AssertionError("Unexpected LLM request: no scripted turn remains")
        return LLMResponse(message=self.turns.popleft())


class FakeSearchProvider:
    def __init__(self, *outcomes: list[SearchResult] | Exception) -> None:
        self.outcomes = deque(outcomes)
        self.calls: list[tuple[str, int]] = []

    async def search(self, query: str, *, limit: int) -> SearchResponse:
        self.calls.append((query, limit))
        if not self.outcomes:
            raise AssertionError("Unexpected search: no scripted outcome remains")
        outcome = self.outcomes.popleft()
        if isinstance(outcome, Exception):
            raise outcome
        return SearchResponse(query=query, results=outcome[:limit])


class BlockingSearchProvider:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def search(self, query: str, *, limit: int) -> SearchResponse:
        self.started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        raise AssertionError("Blocking search must not return normally")


def tool_call(call_id: str, **arguments: str | int) -> LLMMessage:
    return LLMMessage(
        role=LLMRole.ASSISTANT,
        tool_calls=[ToolCall(id=call_id, name="search", arguments=arguments)],
    )


def assistant(content: str) -> LLMMessage:
    return LLMMessage(role=LLMRole.ASSISTANT, content=content)


def source(source_id: str) -> SearchResult:
    return SearchResult(
        source_id=source_id,
        title=f"Rain garden handbook ({source_id})",
        url=f"https://example.org/rain-gardens/{source_id}",
        snippet="Rain gardens help slow and absorb runoff.",
    )


def answer(source_result: SearchResult) -> LLMMessage:
    return assistant(json.dumps({
        "status": "completed",
        "summary": "Rain gardens reduce runoff.",
        "findings": [{
            "statement": "Rain gardens help slow and absorb runoff.",
            "citations": [{"source_id": source_result.source_id}],
        }],
        "sources": [source_result.model_dump(mode="json", exclude={"snippet"})],
        "uncertainty": {
            "status": "sufficient",
            "decision": "answer",
            "rationale": "The synthetic handbook supports the finding.",
        },
    }))


def request() -> ResearchRequest:
    return ResearchRequest(question="How do rain gardens reduce runoff?")


def compose(
    llm: LLMProvider,
    search: SearchProvider,
    *,
    limits: ResearchRunLimits | None = None,
    retry: RetryPolicy | None = None,
) -> ResearchOrchestrator:
    dispatcher = ToolDispatcher([SearchTool(search)])
    agent = ResearchAgent(llm, dispatcher, retry_policy=retry)
    return ResearchOrchestrator(agent, limits or ResearchRunLimits())


class ResearchIntegrationTests(IsolatedAsyncioTestCase):
    def assert_cited_answer(self, report: ResearchReport, expected: SearchResult) -> None:
        self.assertEqual(report.status, ResearchStatus.COMPLETED)
        self.assertEqual(report.uncertainty.decision, UncertaintyDecision.ANSWER)
        self.assertEqual([s.source_id for s in report.sources], [expected.source_id])
        self.assertEqual(report.sources[0].url, expected.url)
        self.assertEqual(
            [c.source_id for f in report.findings for c in f.citations],
            [expected.source_id],
        )

    def tool_output(self, llm: ScriptedLLM, turn: int, call_id: str) -> str:
        message = llm.requests[turn].messages[-1]
        self.assertEqual(message.role, LLMRole.TOOL)
        self.assertEqual(message.tool_name, "search")
        self.assertEqual(message.tool_call_id, call_id)
        self.assertIsInstance(message.content, str)
        return message.content

    async def test_search_retry_then_cited_report(self) -> None:
        handbook = source("handbook")
        search = FakeSearchProvider(ConnectionError("temporary failure"), [handbook])
        llm = ScriptedLLM(tool_call("lookup", query="rain gardens", limit=3), answer(handbook))
        orchestrator = compose(
            llm, search,
            limits=ResearchRunLimits(max_search_calls=1),
            retry=RetryPolicy(max_retries=1, initial_delay_seconds=0),
        )

        report = await orchestrator.run(request())

        self.assert_cited_answer(report, handbook)
        self.assertEqual(search.calls, [("rain gardens", 3)] * 2)
        self.assertEqual(len(llm.requests), 2)
        initial, followup = llm.requests
        self.assertEqual([m.role for m in initial.messages], [LLMRole.SYSTEM, LLMRole.USER])
        self.assertEqual(initial.messages[1].content, request().question)
        self.assertEqual([tool.name for tool in initial.tools], ["search"])
        self.assertIn("query", initial.tools[0].parameters["required"])
        self.assertEqual(followup.messages[:2], initial.messages)
        self.assertEqual(followup.messages[2].tool_calls[0].id, "lookup")
        observed = SearchResponse.model_validate_json(self.tool_output(llm, 1, "lookup"))
        self.assertEqual(observed.query, "rain gardens")
        self.assertEqual(observed.results, [handbook])

    async def test_source_budget_deduplicates_truncates_and_blocks_search(self) -> None:
        handbook, overflow = source("handbook"), source("overflow")
        search = FakeSearchProvider([handbook, handbook, overflow])
        llm = ScriptedLLM(
            tool_call("first", query="rain gardens"),
            tool_call("blocked", query="stormwater guide"),
            answer(handbook),
        )
        orchestrator = compose(llm, search, limits=ResearchRunLimits(max_sources=1))

        report = await orchestrator.run(request())

        self.assert_cited_answer(report, handbook)
        self.assertEqual(search.calls, [("rain gardens", 5)])
        observed = SearchResponse.model_validate_json(self.tool_output(llm, 1, "first"))
        self.assertEqual(observed.results, [handbook])
        self.assertTrue(observed.limit_reached)
        blocked = json.loads(self.tool_output(llm, 2, "blocked"))
        self.assertEqual(blocked["error"]["type"], "source_limit_reached")

    async def test_invalid_arguments_exhaust_budget_and_retrieval_abstains(self) -> None:
        search = FakeSearchProvider()
        query = "rain garden runoff handbook"
        llm = ScriptedLLM(
            tool_call("invalid", limit=3),
            assistant(json.dumps({
                "status": "incomplete",
                "summary": "More evidence is needed.",
                "findings": [],
                "sources": [],
                "uncertainty": {
                    "status": "insufficient",
                    "decision": "retrieve_more",
                    "rationale": "No search results have been collected.",
                    "suggested_queries": [query],
                },
            })),
        )
        orchestrator = compose(llm, search, limits=ResearchRunLimits(max_search_calls=1))

        report = await orchestrator.run(request())

        error = json.loads(self.tool_output(llm, 1, "invalid"))
        self.assertEqual(error["error"]["type"], "invalid_arguments")
        self.assertEqual(search.calls, [])
        self.assertEqual(len(llm.requests), 2)
        self.assertEqual(report.status, ResearchStatus.INCOMPLETE)
        self.assertEqual(report.uncertainty.decision, UncertaintyDecision.ABSTAIN)
        self.assertEqual(report.findings, [])
        self.assertEqual(report.sources, [])
        self.assertTrue(any("budget" in item for item in report.limitations))

    async def test_correction_preserves_search_context(self) -> None:
        handbook = source("handbook")
        search = FakeSearchProvider([handbook])
        invalid = assistant("Rain gardens reduce runoff.")
        llm = ScriptedLLM(tool_call("lookup", query="rain gardens"), invalid, answer(handbook))
        orchestrator = compose(llm, search, limits=ResearchRunLimits(max_iterations=3))

        report = await orchestrator.run(request())

        self.assert_cited_answer(report, handbook)
        self.assertEqual(search.calls, [("rain gardens", 5)])
        self.assertEqual(len(llm.requests), 3)
        correction_history = llm.requests[2].messages
        self.assertEqual(correction_history[:-2], llm.requests[1].messages)
        self.assertEqual(correction_history[-2], invalid)
        self.assertEqual(correction_history[-1].role, LLMRole.USER)
        self.assertIn("json_invalid", correction_history[-1].content)

    async def test_overall_timeout_cancels_in_flight_search(self) -> None:
        search = BlockingSearchProvider()
        llm = ScriptedLLM(tool_call("lookup", query="rain gardens"))
        orchestrator = compose(
            llm, search,
            limits=ResearchRunLimits(max_execution_seconds=1),
            retry=RetryPolicy(max_retries=0, tool_timeout_seconds=10),
        )

        report = await orchestrator.run(request())

        self.assertTrue(search.started.is_set())
        self.assertTrue(search.cancelled.is_set())
        self.assertEqual(len(llm.requests), 1)
        self.assertEqual(report.status, ResearchStatus.INCOMPLETE)
        self.assertEqual(report.uncertainty.decision, UncertaintyDecision.ABSTAIN)
        self.assertEqual(report.sources, [])
        self.assertIn("maximum execution time", report.limitations[0])
