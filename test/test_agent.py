import unittest

from research_agent.application.agent import (
    ResearchAgent
)
from research_agent.application.policies import ResearchRunLimits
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
    ResearchReport,
    ResearchRequest,
    ResearchStatus,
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

        return (
            "Found two relevant sources about Agentic AI."
        )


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

        self.assertEqual(
            tool_messages[0].content,
            "Found two relevant sources about Agentic AI.",
        )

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

        print("Max iterations test: PASSED")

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
