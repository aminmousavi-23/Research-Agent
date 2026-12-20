from pydantic import ValidationError
from research_agent.domain.llm import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMRole,
    ToolCall,
    ToolDefinition,
)

# region Normal Conversation

request = LLMRequest(
    messages=[
        LLMMessage(
            role=LLMRole.USER,
            content="Research AI agents.",
        )
    ]
)

# endregion


# region Tool Calling

tool = ToolDefinition(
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

response = LLMResponse(
    message=LLMMessage(
        role=LLMRole.ASSISTANT,
        tool_calls=[
            ToolCall(
                id="call_123",
                name="search_web",
                arguments={"query": "AI agents"},
            )
        ],
    )
)

# endregion


# region Tool Result

tool_result = LLMMessage(
    role=LLMRole.TOOL,
    tool_call_id="call_123",
    tool_name="search_web",
    content="Found 5 relevant pages.",
)


# endregion


# region Validation Tests

def test_tool_message_requires_call_id() -> None:
    try:
        LLMMessage(
            role=LLMRole.TOOL,
            tool_name="search_web",
            content="Result",
        )
    except ValidationError:
        print("Missing tool_call_id rejected.")
    else:
        raise AssertionError("Missing tool_call_id was accepted.")


def test_tool_message_requires_tool_name() -> None:
    try:
        LLMMessage(
            role=LLMRole.TOOL,
            tool_call_id="call_123",
            content="Result",
        )
    except ValidationError:
        print("Missing tool_name rejected.")
    else:
        raise AssertionError("Missing tool_name was accepted.")


def test_user_message_rejects_tool_name() -> None:
    try:
        LLMMessage(
            role=LLMRole.USER,
            content="Hello",
            tool_name="search_web",
        )
    except ValidationError:
        print("User message with tool_name rejected.")
    else:
        raise AssertionError("Invalid tool_name was accepted.")


def test_assistant_message_rejects_tool_call_id() -> None:
    try:
        LLMMessage(
            role=LLMRole.ASSISTANT,
            content="Hello",
            tool_call_id="call_123",
        )
    except ValidationError:
        print("Assistant message with tool_call_id rejected.")
    else:
        raise AssertionError("Invalid tool_call_id was accepted.")


# endregion


# region Execution

if __name__ == "__main__":
    test_tool_message_requires_call_id()
    test_tool_message_requires_tool_name()
    test_user_message_rejects_tool_name()
    test_assistant_message_rejects_tool_call_id()

    print("LLM domain models validated successfully.")

# endregion
