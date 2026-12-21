import json
import unittest

from research_agent.application.agent import ResearchAgent
from research_agent.application.policies import (
    AgentStopReason,
    ResearchRunLimits,
    SelfCorrectionPolicy,
)
from research_agent.application.state import ResearchState
from research_agent.domain.llm import LLMMessage, LLMRequest, LLMResponse, LLMRole
from research_agent.domain.models import (
    EvidenceAssessment,
    EvidenceStatus,
    ResearchReport,
    ResearchRequest,
    ResearchStatus,
    UncertaintyDecision,
)


class FakeLLMProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests: list[LLMRequest] = []

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(LLMRequest(messages=list(request.messages), tools=list(request.tools)))
        if not self.responses:
            raise AssertionError("Unexpected LLM call.")
        return self.responses.pop(0)


class FakeToolDispatcher:
    definitions = []

    def is_search_tool(self, tool_name: str) -> bool:
        return False


def assistant_response(content: str | None) -> LLMResponse:
    return LLMResponse(message=LLMMessage(role=LLMRole.ASSISTANT, content=content))


def valid_report_json() -> str:
    return ResearchReport(
        status=ResearchStatus.COMPLETED,
        summary="A valid research summary.",
        findings=[],
        sources=[],
        limitations=[],
        uncertainty=EvidenceAssessment(
            status=EvidenceStatus.SUFFICIENT,
            decision=UncertaintyDecision.ANSWER,
            rationale="The evidence is sufficient for this test response.",
        ),
    ).model_dump_json()


def initial_state() -> ResearchState:
    return {
        "request": ResearchRequest(question="Explain agentic systems."),
        "search_queries": [],
        "search_results": [],
        "documents": [],
        "evidence": [],
        "iteration_count": 0,
    }


class TestSelfCorrection(unittest.IsolatedAsyncioTestCase):
    def create_agent(self, llm, max_attempts=2):
        return ResearchAgent(
            llm=llm,
            tool_dispatcher=FakeToolDispatcher(),
            self_correction_policy=SelfCorrectionPolicy(max_attempts=max_attempts),
        )

    async def test_valid_incomplete_report_is_not_marked_as_correction_exhausted(self):
        incomplete_report = ResearchReport(
            status=ResearchStatus.INCOMPLETE,
            summary="The available evidence is insufficient.",
            findings=[],
            sources=[],
            limitations=["Insufficient evidence."],
            uncertainty=EvidenceAssessment(
                status=EvidenceStatus.MISSING,
                decision=UncertaintyDecision.ABSTAIN,
                rationale="No supporting evidence is available.",
            ),
        ).model_dump_json()
        llm = FakeLLMProvider([assistant_response(incomplete_report)])

        result = await self.create_agent(llm).run(
            initial_state(), limits=ResearchRunLimits(max_iterations=3)
        )

        self.assertEqual(result["status"], ResearchStatus.INCOMPLETE)
        self.assertEqual(result["stop_reason"], AgentStopReason.ABSTAINED)
        self.assertEqual(result["correction_attempt_count"], 0)

    async def test_invalid_json_is_corrected(self):
        llm = FakeLLMProvider([
            assistant_response("not-json"),
            assistant_response(valid_report_json()),
        ])
        state = initial_state()

        result = await self.create_agent(llm).run(
            state, limits=ResearchRunLimits(max_iterations=3)
        )

        self.assertEqual(result["status"], ResearchStatus.COMPLETED)
        self.assertTrue(result["correction_succeeded"])
        self.assertEqual(result["correction_attempt_count"], 1)
        self.assertEqual(result["iteration_count"], 2)
        self.assertEqual(result["stop_reason"], AgentStopReason.FINAL_RESPONSE)
        self.assertEqual(len(llm.requests), 2)
        self.assertIn("validation feedback", llm.requests[1].messages[-1].content.lower())

    async def test_invalid_schema_is_corrected(self):
        llm = FakeLLMProvider([
            assistant_response(json.dumps({"status": "completed"})),
            assistant_response(valid_report_json()),
        ])
        result = await self.create_agent(llm).run(
            initial_state(), limits=ResearchRunLimits(max_iterations=3)
        )
        self.assertEqual(result["status"], ResearchStatus.COMPLETED)
        self.assertTrue(result["correction_succeeded"])

    async def test_exhausted_corrections_returns_incomplete(self):
        llm = FakeLLMProvider([
            assistant_response("bad-json"),
            assistant_response("still-bad"),
            assistant_response("also-bad"),
        ])
        result = await self.create_agent(llm, max_attempts=2).run(
            initial_state(), limits=ResearchRunLimits(max_iterations=5)
        )
        self.assertEqual(result["status"], ResearchStatus.INCOMPLETE)
        self.assertEqual(result["correction_attempt_count"], 2)
        self.assertFalse(result["correction_succeeded"])
        self.assertEqual(result["stop_reason"], AgentStopReason.CORRECTION_EXHAUSTED)
        self.assertEqual(len(llm.requests), 3)

    async def test_correction_respects_remaining_iteration_budget(self):
        llm = FakeLLMProvider([assistant_response("invalid")])
        result = await self.create_agent(llm, max_attempts=3).run(
            initial_state(), limits=ResearchRunLimits(max_iterations=1)
        )
        self.assertEqual(result["status"], ResearchStatus.INCOMPLETE)
        self.assertEqual(result["correction_attempt_count"], 0)
        self.assertEqual(result["iteration_count"], 1)
        self.assertEqual(len(llm.requests), 1)

    async def test_tool_calls_are_not_executed_during_correction(self):
        from research_agent.domain.llm import ToolCall
        llm = FakeLLMProvider([
            assistant_response("invalid"),
            LLMResponse(message=LLMMessage(
                role=LLMRole.ASSISTANT,
                content=None,
                tool_calls=[ToolCall(id="call_1", name="dangerous", arguments={})],
            )),
        ])
        result = await self.create_agent(llm, max_attempts=1).run(
            initial_state(), limits=ResearchRunLimits(max_iterations=3)
        )
        self.assertEqual(result["status"], ResearchStatus.INCOMPLETE)
        self.assertEqual(result["correction_attempt_count"], 1)
        self.assertEqual(result["stop_reason"], AgentStopReason.CORRECTION_EXHAUSTED)

    async def test_zero_correction_attempts_preserves_incomplete_behavior(self):
        llm = FakeLLMProvider([assistant_response("invalid")])
        result = await self.create_agent(llm, max_attempts=0).run(
            initial_state(), limits=ResearchRunLimits(max_iterations=3)
        )
        self.assertEqual(result["status"], ResearchStatus.INCOMPLETE)
        self.assertEqual(result["correction_attempt_count"], 0)
        self.assertEqual(len(llm.requests), 1)


if __name__ == "__main__":
    unittest.main()
