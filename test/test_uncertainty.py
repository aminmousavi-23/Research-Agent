import json
import unittest

from research_agent.application.agent import ResearchAgent
from research_agent.application.policies import (
    AgentStopReason,
    ResearchRunLimits,
    UncertaintyPolicy,
)
from research_agent.application.state import ResearchState
from research_agent.domain.llm import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMRole,
    ToolCall,
    ToolDefinition,
)
from research_agent.domain.models import (
    EvidenceAssessment,
    Citation,
    EvidenceStatus,
    ResearchFinding,
    ResearchReport,
    ResearchRequest,
    ResearchStatus,
    SearchResponse,
    SourceReference,
    SearchResult,
    UncertaintyDecision,
)


class FakeLLMProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests: list[LLMRequest] = []

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(
            LLMRequest(messages=list(request.messages), tools=list(request.tools))
        )
        if not self.responses:
            raise AssertionError("Unexpected LLM call.")
        return self.responses.pop(0)


class FakeToolDispatcher:
    def __init__(self):
        self.executed_calls: list[ToolCall] = []
        self.definitions = [
            ToolDefinition(
                name="search_web",
                description="Search the web for information.",
                parameters={"type": "object", "properties": {"query": {"type": "string"}}},
            )
        ]

    def is_search_tool(self, tool_name: str) -> bool:
        return tool_name == "search_web"

    @staticmethod
    def error_result(*, error_type: str, message: str) -> str:
        return json.dumps({
            "ok": False,
            "error": {"type": error_type, "message": message, "details": []},
        })

    async def execute(self, tool_call: ToolCall) -> str:
        self.executed_calls.append(tool_call)
        return SearchResponse(
            query=tool_call.arguments["query"],
            results=[
                SearchResult(
                    source_id="source-001",
                    title="Official research source",
                    url="https://example.com/source-001",
                    snippet="A relevant source snippet.",
                )
            ],
        ).model_dump_json()


def assessment(
    status: EvidenceStatus,
    decision: UncertaintyDecision,
    *,
    suggested_queries=None,
    clarification_question=None,
) -> EvidenceAssessment:
    return EvidenceAssessment(
        status=status,
        decision=decision,
        rationale=f"Assessment: {status.value}.",
        suggested_queries=suggested_queries or [],
        clarification_question=clarification_question,
    )


def report_response(uncertainty: EvidenceAssessment) -> LLMResponse:
    report = ResearchReport(
        status=(
            ResearchStatus.COMPLETED
            if uncertainty.decision in {
                UncertaintyDecision.ANSWER,
                UncertaintyDecision.QUALIFY,
                UncertaintyDecision.RETRIEVE_MORE,
            }
            else ResearchStatus.INCOMPLETE
        ),
        summary="A test research summary.",
        findings=[],
        sources=[],
        limitations=[],
        uncertainty=uncertainty,
    )
    return LLMResponse(
        message=LLMMessage(
            role=LLMRole.ASSISTANT,
            content=report.model_dump_json(),
        )
    )


def search_response(query: str = "follow-up query") -> LLMResponse:
    return LLMResponse(
        message=LLMMessage(
            role=LLMRole.ASSISTANT,
            content=None,
            tool_calls=[
                ToolCall(
                    id="call_search_001",
                    name="search_web",
                    arguments={"query": query},
                )
            ],
        )
    )


def initial_state() -> ResearchState:
    return {
        "request": ResearchRequest(question="Explain agent uncertainty."),
        "search_queries": [],
        "search_results": [],
        "documents": [],
        "evidence": [],
        "iteration_count": 0,
    }


class TestUncertaintyHandling(unittest.IsolatedAsyncioTestCase):
    def create_agent(self, llm, dispatcher=None, policy=None):
        return ResearchAgent(
            llm=llm,
            tool_dispatcher=dispatcher or FakeToolDispatcher(),
            uncertainty_policy=policy or UncertaintyPolicy(),
        )

    async def test_retrieve_more_continues_research_with_suggested_queries(self):
        llm = FakeLLMProvider([
            report_response(assessment(
                EvidenceStatus.INSUFFICIENT,
                UncertaintyDecision.RETRIEVE_MORE,
                suggested_queries=["official policy source"],
            )),
            search_response("official policy source"),
            report_response(assessment(
                EvidenceStatus.SUFFICIENT,
                UncertaintyDecision.ANSWER,
            )),
        ])
        dispatcher = FakeToolDispatcher()
        agent = self.create_agent(llm, dispatcher)

        result = await agent.run(
            initial_state(),
            limits=ResearchRunLimits(max_iterations=4),
        )

        self.assertEqual(result["status"], ResearchStatus.COMPLETED)
        self.assertEqual(result["stop_reason"], AgentStopReason.FINAL_RESPONSE)
        self.assertEqual(result["uncertainty_retrieval_count"], 1)
        self.assertEqual(result["search_call_count"], 1)
        self.assertEqual(len(dispatcher.executed_calls), 1)
        self.assertIn(
            "official policy source",
            llm.requests[1].messages[-1].content,
        )

    async def test_retrieve_more_abstains_when_search_budget_is_exhausted(self):
        llm = FakeLLMProvider([
            report_response(assessment(
                EvidenceStatus.MISSING,
                UncertaintyDecision.RETRIEVE_MORE,
                suggested_queries=["find authoritative source"],
            )),
        ])
        state = initial_state()
        state["search_call_count"] = 1

        result = await self.create_agent(llm).run(
            state,
            limits=ResearchRunLimits(max_iterations=3, max_search_calls=1),
        )

        self.assertEqual(result["status"], ResearchStatus.INCOMPLETE)
        self.assertEqual(result["stop_reason"], AgentStopReason.RETRIEVAL_BUDGET_EXHAUSTED)
        self.assertEqual(result["final_report"].uncertainty.decision, UncertaintyDecision.ABSTAIN)
        self.assertEqual(len(llm.requests), 1)

    async def test_retrieve_more_returns_qualified_partial_when_collected_citations_exist(self):
        partial_report = ResearchReport(
            status=ResearchStatus.INCOMPLETE,
            summary="A partial finding is available.",
            findings=[
                ResearchFinding(
                    statement="A source supports this partial finding.",
                    citations=[Citation(source_id="source-001")],
                )
            ],
            sources=[
                SourceReference(
                    source_id="source-001",
                    title="Collected source",
                    url="https://example.com/source-001",
                )
            ],
            limitations=[],
            uncertainty=assessment(
                EvidenceStatus.INSUFFICIENT,
                UncertaintyDecision.RETRIEVE_MORE,
                suggested_queries=["more evidence"],
            ),
        )
        llm = FakeLLMProvider([
            LLMResponse(message=LLMMessage(
                role=LLMRole.ASSISTANT,
                content=partial_report.model_dump_json(),
            )),
        ])
        state = initial_state()
        state["search_call_count"] = 1
        state["search_results"] = [
            SearchResult(
                source_id="source-001",
                title="Collected source",
                url="https://example.com/source-001",
            )
        ]

        result = await self.create_agent(llm).run(
            state,
            limits=ResearchRunLimits(max_iterations=3, max_search_calls=1),
        )

        self.assertEqual(result["status"], ResearchStatus.COMPLETED)
        self.assertEqual(result["stop_reason"], AgentStopReason.RETRIEVAL_BUDGET_EXHAUSTED)
        self.assertEqual(result["final_report"].uncertainty.decision, UncertaintyDecision.QUALIFY)
        self.assertTrue(result["final_report"].limitations)

    async def test_retrieve_more_abstains_when_no_search_tool_is_registered(self):
        llm = FakeLLMProvider([
            report_response(assessment(
                EvidenceStatus.MISSING,
                UncertaintyDecision.RETRIEVE_MORE,
                suggested_queries=["find authoritative source"],
            )),
        ])
        dispatcher = FakeToolDispatcher()
        dispatcher.definitions = []

        result = await self.create_agent(llm, dispatcher).run(
            initial_state(), limits=ResearchRunLimits(max_iterations=3)
        )

        self.assertEqual(result["stop_reason"], AgentStopReason.RETRIEVAL_UNAVAILABLE)
        self.assertEqual(result["status"], ResearchStatus.INCOMPLETE)
        self.assertEqual(len(dispatcher.executed_calls), 0)

    async def test_retrieve_more_respects_iteration_limit(self):
        llm = FakeLLMProvider([
            report_response(assessment(
                EvidenceStatus.INSUFFICIENT,
                UncertaintyDecision.RETRIEVE_MORE,
                suggested_queries=["one more query"],
            )),
        ])

        result = await self.create_agent(llm).run(
            initial_state(), limits=ResearchRunLimits(max_iterations=1)
        )

        self.assertEqual(result["stop_reason"], AgentStopReason.RETRIEVAL_BUDGET_EXHAUSTED)
        self.assertEqual(result["iteration_count"], 1)
        self.assertEqual(len(llm.requests), 1)

    async def test_retrieve_more_respects_retrieval_round_limit(self):
        llm = FakeLLMProvider([
            report_response(assessment(
                EvidenceStatus.INSUFFICIENT,
                UncertaintyDecision.RETRIEVE_MORE,
                suggested_queries=["another query"],
            )),
        ])
        agent = self.create_agent(
            llm,
            policy=UncertaintyPolicy(max_retrieval_rounds=0),
        )

        result = await agent.run(
            initial_state(),
            limits=ResearchRunLimits(max_iterations=3),
        )

        self.assertEqual(result["stop_reason"], AgentStopReason.RETRIEVAL_BUDGET_EXHAUSTED)
        self.assertEqual(result["uncertainty_retrieval_count"], 0)
        self.assertEqual(len(llm.requests), 1)

    async def test_ask_user_returns_clarification_required(self):
        llm = FakeLLMProvider([
            report_response(assessment(
                EvidenceStatus.AMBIGUOUS,
                UncertaintyDecision.ASK_USER,
                clarification_question="Which country should the policy apply to?",
            )),
        ])

        result = await self.create_agent(llm).run(
            initial_state(), limits=ResearchRunLimits(max_iterations=3)
        )

        self.assertEqual(result["status"], ResearchStatus.INCOMPLETE)
        self.assertEqual(result["stop_reason"], AgentStopReason.CLARIFICATION_REQUIRED)
        self.assertIn(
            "Which country",
            result["final_report"].limitations[-1],
        )

    async def test_abstain_clears_findings(self):
        llm = FakeLLMProvider([
            report_response(assessment(
                EvidenceStatus.CONFLICTING,
                UncertaintyDecision.ABSTAIN,
            )),
        ])

        result = await self.create_agent(llm).run(
            initial_state(), limits=ResearchRunLimits(max_iterations=3)
        )

        self.assertEqual(result["status"], ResearchStatus.INCOMPLETE)
        self.assertEqual(result["stop_reason"], AgentStopReason.ABSTAINED)
        self.assertEqual(result["final_report"].findings, [])

    async def test_qualify_returns_completed_report_with_limitation(self):
        llm = FakeLLMProvider([
            report_response(assessment(
                EvidenceStatus.INSUFFICIENT,
                UncertaintyDecision.QUALIFY,
            )),
        ])

        result = await self.create_agent(llm).run(
            initial_state(), limits=ResearchRunLimits(max_iterations=3)
        )

        self.assertEqual(result["status"], ResearchStatus.COMPLETED)
        self.assertEqual(result["stop_reason"], AgentStopReason.QUALIFIED_RESPONSE)
        self.assertTrue(result["final_report"].limitations)


if __name__ == "__main__":
    unittest.main()
