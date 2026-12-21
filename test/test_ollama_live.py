"""Opt-in smoke test against a running Ollama server and a tool-capable model."""

import os
from unittest import IsolatedAsyncioTestCase, skipUnless
from uuid import uuid4

from research_agent.domain.llm import LLMMessage, LLMRequest, LLMRole, ToolDefinition
from research_agent.infrastructure.llm.ollama import (
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_MODEL,
    OllamaError,
    OllamaLLMProvider,
)


@skipUnless(os.getenv("RUN_OLLAMA_SMOKE") == "1", "set RUN_OLLAMA_SMOKE=1 to run against Ollama")
class LiveOllamaSmokeTests(IsolatedAsyncioTestCase):
    async def test_model_uses_tool_result(self) -> None:
        provider = OllamaLLMProvider(
            model=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
            base_url=os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_HOST),
            timeout_seconds=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120")),
        )
        tools = [ToolDefinition(
            name="lookup_color",
            description="Look up the registration color code for a trial item. Call only once per item.",
            parameters={
                "type": "object",
                "properties": {"item": {"type": "string", "description": "The item name"}},
                "required": ["item"],
            },
        )]
        messages = [
            LLMMessage(role=LLMRole.SYSTEM, content=(
                "Use the lookup_color tool once to answer the user. After receiving its result, "
                "reply with the code from the tool result, without calling any more tools."
            )),
            LLMMessage(role=LLMRole.USER, content="Look up the registration color code for orchid."),
        ]
        try:
            first = await provider.generate(LLMRequest(messages=messages, tools=tools))
            self.assertEqual(len(first.message.tool_calls), 1, "Expected one lookup_color call")
            call = first.message.tool_calls[0]
            self.assertEqual(call.name, "lookup_color")
            item = call.arguments.get("item")
            self.assertIsInstance(item, str)
            self.assertEqual(item.lower(), "orchid")
            code = f"violet-{uuid4().hex[:6]}"
            messages.extend([first.message, LLMMessage(
                role=LLMRole.TOOL, content=f"The registration color code is {code}.",
                tool_name=call.name, tool_call_id=call.id,
            )])
            second = await provider.generate(LLMRequest(messages=messages, tools=tools))
        except OllamaError as exc:
            self.fail(f"Live Ollama call failed: {exc} Check ollama serve, the host and the installed model.")

        self.assertEqual(second.message.tool_calls, [])
        self.assertIn(code, second.message.content or "")
