import unittest

from pydantic import ValidationError

from research_agent.domain.llm import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMRole,
    ToolCall,
    ToolDefinition,
)


# region Test Fixtures

def create_tool_call() -> ToolCall:
    return ToolCall(
        id="call_123",
        name="search_web",
        arguments={"query": "AI agents"},
    )


def create_tool_definition() -> ToolDefinition:
    return ToolDefinition(
        name="search_web",
        description="Search the web for relevant information.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
            },
            "required": ["query"],
        },
    )


# endregion


# region LLM Message Tests

class TestLLMMessage(unittest.TestCase):

    def test_user_message_with_content_is_valid(self) -> None:
        message = LLMMessage(
            role=LLMRole.USER,
            content="Research AI agents.",
        )

        self.assertEqual(message.role, LLMRole.USER)
        self.assertEqual(message.content, "Research AI agents.")

    def test_assistant_message_with_tool_calls_is_valid(self) -> None:
        message = LLMMessage(
            role=LLMRole.ASSISTANT,
            tool_calls=[create_tool_call()],
        )

        self.assertEqual(len(message.tool_calls), 1)
        self.assertEqual(message.tool_calls[0].name, "search_web")

    def test_tool_message_with_required_fields_is_valid(self) -> None:
        message = LLMMessage(
            role=LLMRole.TOOL,
            tool_call_id="call_123",
            tool_name="search_web",
            content="Found 5 relevant pages.",
        )

        self.assertEqual(message.role, LLMRole.TOOL)
        self.assertEqual(message.tool_call_id, "call_123")
        self.assertEqual(message.tool_name, "search_web")
        self.assertEqual(message.content, "Found 5 relevant pages.")

    def test_tool_message_requires_call_id(self) -> None:
        with self.assertRaises(ValidationError):
            LLMMessage(
                role=LLMRole.TOOL,
                tool_name="search_web",
                content="Result",
            )

    def test_tool_message_requires_tool_name(self) -> None:
        with self.assertRaises(ValidationError):
            LLMMessage(
                role=LLMRole.TOOL,
                tool_call_id="call_123",
                content="Result",
            )

    def test_tool_message_requires_content(self) -> None:
        with self.assertRaises(ValidationError):
            LLMMessage(
                role=LLMRole.TOOL,
                tool_call_id="call_123",
                tool_name="search_web",
            )

    def test_tool_message_rejects_tool_calls(self) -> None:
        with self.assertRaises(ValidationError):
            LLMMessage(
                role=LLMRole.TOOL,
                tool_call_id="call_123",
                tool_name="search_web",
                content="Result",
                tool_calls=[create_tool_call()],
            )

    def test_non_tool_message_rejects_tool_call_id(self) -> None:
        with self.assertRaises(ValidationError):
            LLMMessage(
                role=LLMRole.ASSISTANT,
                content="Hello",
                tool_call_id="call_123",
            )

    def test_non_tool_message_rejects_tool_name(self) -> None:
        with self.assertRaises(ValidationError):
            LLMMessage(
                role=LLMRole.USER,
                content="Hello",
                tool_name="search_web",
            )

    def test_only_assistant_message_can_contain_tool_calls(self) -> None:
        with self.assertRaises(ValidationError):
            LLMMessage(
                role=LLMRole.USER,
                content="Hello",
                tool_calls=[create_tool_call()],
            )

    def test_non_assistant_message_requires_content(self) -> None:
        with self.assertRaises(ValidationError):
            LLMMessage(role=LLMRole.USER)


# endregion


# region LLM Request and Response Tests

class TestLLMRequestAndResponse(unittest.TestCase):

    def test_request_with_user_message_is_valid(self) -> None:
        request = LLMRequest(
            messages=[
                LLMMessage(
                    role=LLMRole.USER,
                    content="Research AI agents.",
                )
            ],
            tools=[create_tool_definition()],
        )

        self.assertEqual(len(request.messages), 1)
        self.assertEqual(len(request.tools), 1)

    def test_response_requires_assistant_message(self) -> None:
        with self.assertRaises(ValidationError):
            LLMResponse(
                message=LLMMessage(
                    role=LLMRole.USER,
                    content="Not an assistant response.",
                )
            )

    def test_response_with_assistant_tool_call_is_valid(self) -> None:
        response = LLMResponse(
            message=LLMMessage(
                role=LLMRole.ASSISTANT,
                tool_calls=[create_tool_call()],
            )
        )

        self.assertEqual(
            response.message.tool_calls[0].id,
            "call_123",
        )


# endregion


if __name__ == "__main__":
    unittest.main(verbosity=2)
