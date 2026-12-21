import unittest

from research_agent.application.agent import (
    ResearchAgent
)
from research_agent.application.policies import ResearchRunLimits, SelfCorrectionPolicy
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
    EvidenceStatus,
    ResearchReport,
    ResearchRequest,
    ResearchStatus,
    SearchResponse,
    UncertaintyDecision,
    SearchResult,
)


# region Fake LLM Provider

class FakeLLMProvider:

    def __init__(
            self,
            responses: list[LLMResponse],
    ) -> None:
        self._responses = responses
        self.requests: list[LLMRequest] = []

    async def generate(
            self,
            request: LLMRequest,
    ) -> LLMResponse:
        # Keep a snapshot of the conversation at request time.
        self.requests.append(
            LLMRequest(
                messages=list(request.messages),
                tools=list(request.tools),
            )
        )

        if not self._responses:
            raise RuntimeError("No fake LLM responses available.")

        return self._responses.pop(0)


# endregion


# region Fake Tool Dispatcher

class FakeToolDispatcher:

    def __init__(self) -> None:
        self.executed_calls: list[ToolCall] = []

    def is_search_tool(self, tool_name: str) -> bool:
        return tool_name == "search_web"

    @staticmethod
    def error_result(*, error_type: str, message: str) -> str:
        import json
        return json.dumps({
            "ok": False,
            "error": {"type": error_type, "message": message, "details": []},
        })

    @property
    def definitions(self) -> list[ToolDefinition]:
        return [
            ToolDefinition(
                name="search_web",
                description="Search the web for relevant information.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"}
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            )
        ]

    async def execute(
            self,
            tool_call: ToolCall,
    ) -> str:
        self.executed_calls.append(tool_call)

        return SearchResponse(
            query="Agentic AI",
            results=[
                SearchResult(
                    source_id="source-001",
                    title="Agentic AI overview",
                    url="https://example.com/agentic-ai",
                ),
                SearchResult(
                    source_id="source-002",
                    title="Agentic systems",
                    url="https://example.com/agentic-systems",
                ),
            ],
        ).model_dump_json()


# endregion


# region Test Helpers

def create_initial_state() -> ResearchState:
    return ResearchState(
        request=ResearchRequest(
            question="What is Agentic AI?"
        ),
        search_queries=[],
        search_results=[],
        documents=[],
        evidence=[],
        iteration_count=0,
    )


def create_tool_call_response() -> LLMResponse:
    return LLMResponse(
        message=LLMMessage(
            role=LLMRole.ASSISTANT,
            content=None,
            tool_calls=[
                ToolCall(
                    id="call_search_001",
                    name="search_web",
                    arguments={
                        "query": "Agentic AI"
                    },
                )
            ],
        )
    )


def create_final_response() -> LLMResponse:
    report = ResearchReport(
        status=ResearchStatus.COMPLETED,
        summary="Agentic AI systems use models and tools to complete tasks.",
        findings=[],
        sources=[],
        limitations=[],
        uncertainty=EvidenceAssessment(
            status=EvidenceStatus.SUFFICIENT,
            decision=UncertaintyDecision.ANSWER,
            rationale="The available evidence is sufficient for this test response.",
        ),
    )

    return LLMResponse(
        message=LLMMessage(
            role=LLMRole.ASSISTANT,
            content=report.model_dump_json(),
        )
    )


# endregion


# region Research Agent Tests

class ResearchAgentTests(unittest.IsolatedAsyncioTestCase):

    async def test_tool_call_then_final_response(self) -> None:
        llm = FakeLLMProvider(
            responses=[
                create_tool_call_response(),
                create_final_response(),
            ]
        )

        dispatcher = FakeToolDispatcher()

        agent = ResearchAgent(
            llm=llm,
            tool_dispatcher=dispatcher,
        )

        state = create_initial_state()

        result = await agent.run(
            state,
            limits=ResearchRunLimits(max_iterations=3),
        )

        # The model should be called twice.
        self.assertEqual(len(llm.requests), 2)

        # The dispatcher should execute exactly one tool call.
        self.assertEqual(len(dispatcher.executed_calls), 1)

        # The final report should be completed.
        self.assertEqual(
            result["final_report"].status,
            ResearchStatus.COMPLETED,
        )

        # Inspect the conversation sent in the second LLM request.
        second_request_messages = llm.requests[1].messages

        tool_messages = [
            message
            for message in second_request_messages
            if message.role == LLMRole.TOOL
        ]

        self.assertEqual(len(tool_messages), 1)

        self.assertEqual(
            tool_messages[0].tool_call_id,
            "call_search_001",
        )

        self.assertEqual(
            tool_messages[0].tool_name,
            "search_web",
        )

        search_payload = SearchResponse.model_validate_json(
            tool_messages[0].content
        )
        self.assertEqual(search_payload.query, "Agentic AI")
        self.assertEqual(len(search_payload.results), 2)
        self.assertEqual(result["search_call_count"], 1)
        self.assertEqual(result["source_count"], 2)

        print("Tool call and conversation history test: PASSED")

    async def test_max_iterations_returns_incomplete(self) -> None:
        llm = FakeLLMProvider(
            responses=[
                create_tool_call_response(),
            ]
        )

        dispatcher = FakeToolDispatcher()

        agent = ResearchAgent(
            llm=llm,
            tool_dispatcher=dispatcher,
        )

        state = create_initial_state()

        result = await agent.run(
            state,
            limits=ResearchRunLimits(max_iterations=1),
        )

        # Only one LLM request should be made.
        self.assertEqual(len(llm.requests), 1)

        # The tool must not execute because no iteration remains.
        self.assertEqual(len(dispatcher.executed_calls), 0)

        self.assertEqual(
            result["final_report"].status,
            ResearchStatus.INCOMPLETE,
        )

        self.assertEqual(
            result["status"],
            ResearchStatus.INCOMPLETE,
        )
        self.assertEqual(result["stop_reason"].value, "max_iterations")

        print("Max iterations test: PASSED")

    async def test_max_search_calls_blocks_additional_searches(self) -> None:
        llm = FakeLLMProvider(
            responses=[
                create_tool_call_response(),
                create_tool_call_response(),
                create_final_response(),
            ]
        )
        dispatcher = FakeToolDispatcher()
        agent = ResearchAgent(llm=llm, tool_dispatcher=dispatcher)

        result = await agent.run(
            create_initial_state(),
            limits=ResearchRunLimits(
                max_iterations=4,
                max_search_calls=1,
                max_sources=10,
            ),
        )

        self.assertEqual(len(dispatcher.executed_calls), 1)
        self.assertEqual(result["search_call_count"], 1)
        self.assertEqual(result["final_report"].status, ResearchStatus.COMPLETED)
        self.assertEqual(result["stop_reason"].value, "final_response")

        third_request_messages = llm.requests[2].messages
        blocked_tool_message = [
            message for message in third_request_messages
            if message.role == LLMRole.TOOL
        ][-1]
        import json
        payload = json.loads(blocked_tool_message.content)
        self.assertEqual(
            payload["error"]["type"],
            "search_call_limit_reached",
        )

    async def test_max_sources_caps_accepted_search_results(self) -> None:
        llm = FakeLLMProvider(
            responses=[
                create_tool_call_response(),
                create_final_response(),
            ]
        )
        dispatcher = FakeToolDispatcher()
        agent = ResearchAgent(llm=llm, tool_dispatcher=dispatcher)

        result = await agent.run(
            create_initial_state(),
            limits=ResearchRunLimits(
                max_iterations=3,
                max_search_calls=3,
                max_sources=1,
            ),
        )

        self.assertEqual(result["source_count"], 1)
        self.assertEqual(len(result["search_results"]), 1)
        tool_message = [
            message for message in llm.requests[1].messages
            if message.role == LLMRole.TOOL
        ][0]
        search_payload = SearchResponse.model_validate_json(tool_message.content)
        self.assertEqual(len(search_payload.results), 1)
        self.assertTrue(search_payload.limit_reached)

    async def test_duplicate_sources_do_not_consume_source_budget(self) -> None:
        llm = FakeLLMProvider(
            responses=[
                create_tool_call_response(),
                create_tool_call_response(),
                create_final_response(),
            ]
        )
        dispatcher = FakeToolDispatcher()
        agent = ResearchAgent(llm=llm, tool_dispatcher=dispatcher)

        state = create_initial_state()
        state["search_results"] = [
            SearchResult(
                source_id="source-001",
                title="Existing source",
                url="https://example.com/existing",
            )
        ]
        state["source_count"] = 1

        result = await agent.run(
            state,
            limits=ResearchRunLimits(
                max_iterations=4,
                max_search_calls=3,
                max_sources=2,
            ),
        )

        self.assertEqual(result["source_count"], 2)
        self.assertEqual(
            len({item.source_id for item in result["search_results"]}),
            2,
        )
        blocked_tool_message = [
            message for message in llm.requests[2].messages
            if message.role == LLMRole.TOOL
        ][-1]
        import json
        payload = json.loads(blocked_tool_message.content)
        self.assertEqual(payload["error"]["type"], "source_limit_reached")

    async def test_invalid_search_payload_is_rejected_without_adding_sources(self) -> None:
        class InvalidSearchDispatcher(FakeToolDispatcher):
            async def execute(self, tool_call: ToolCall) -> str:
                self.executed_calls.append(tool_call)
                return "not-a-search-response"

        llm = FakeLLMProvider(
            responses=[
                create_tool_call_response(),
                create_final_response(),
            ]
        )
        dispatcher = InvalidSearchDispatcher()
        agent = ResearchAgent(llm=llm, tool_dispatcher=dispatcher)

        result = await agent.run(
            create_initial_state(),
            limits=ResearchRunLimits(max_iterations=3),
        )

        self.assertEqual(result["source_count"], 0)
        self.assertEqual(result["search_results"], [])
        tool_message = [
            message for message in llm.requests[1].messages
            if message.role == LLMRole.TOOL
        ][0]
        import json
        payload = json.loads(tool_message.content)
        self.assertEqual(
            payload["error"]["type"],
            "invalid_search_response",
        )

    async def test_invalid_json_returns_incomplete(self) -> None:
        llm = FakeLLMProvider(
            responses=[
                LLMResponse(
                    message=LLMMessage(
                        role=LLMRole.ASSISTANT,
                        content="This is not valid JSON.",
                    )
                )
            ]
        )

        dispatcher = FakeToolDispatcher()

        agent = ResearchAgent(
            llm=llm,
            tool_dispatcher=dispatcher,
            self_correction_policy=SelfCorrectionPolicy(max_attempts=0),
        )

        state = create_initial_state()

        result = await agent.run(
            state,
            limits=ResearchRunLimits(max_iterations=3),
        )

        self.assertEqual(len(llm.requests), 1)

        self.assertEqual(
            result["final_report"].status,
            ResearchStatus.INCOMPLETE,
        )

        self.assertEqual(
            result["status"],
            ResearchStatus.INCOMPLETE,
        )

        print("Invalid JSON response test: PASSED")


# endregion


if __name__ == "__main__":
    unittest.main(verbosity=2)
