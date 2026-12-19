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
    content="Found 5 relevant pages.",
)

# endregion


print("LLM domain models validated successfully.")
