"""Offline tests of the Ollama adapter's HTTP and domain boundaries."""

import asyncio
import json
from unittest import IsolatedAsyncioTestCase, TestCase

import httpx

from research_agent.domain.llm import LLMMessage, LLMRequest, LLMRole, ToolDefinition
from research_agent.infrastructure.llm.ollama import (
    OllamaConnectionError,
    OllamaHTTPError,
    OllamaLLMProvider,
    OllamaResponseError,
    OllamaTimeoutError,
)


def chat_response(**message: object) -> httpx.Response:
    return httpx.Response(200, json={"done": True, "message": {"role": "assistant", **message}})


def user_message(text: str = "How do rain gardens work?") -> LLMMessage:
    return LLMMessage(role=LLMRole.USER, content=text)


class OllamaAdapterTests(IsolatedAsyncioTestCase):
    def provider(self, handler, *, timeout: float = 2.0) -> OllamaLLMProvider:
        # Even with a redirect-enabled client, the adapter must not resend a prompt.
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True)
        self.addAsyncCleanup(client.aclose)
        return OllamaLLMProvider(
            "test-model:latest", base_url="http://testserver/service/",
            timeout_seconds=timeout, client=client,
        )

    async def test_tool_call_and_result_round_trip(self) -> None:
        payloads = []
        tool_calls = [
            {"function": {"name": "lookup", "arguments": {"topic": topic}}}
            for topic in ("rain gardens", "آب باران")
        ]

        def handle(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.method, "POST")
            self.assertEqual(str(request.url), "http://testserver/service/api/chat")
            self.assertEqual(request.headers["content-type"], "application/json")
            payloads.append(json.loads(request.content))
            if len(payloads) == 1:
                return chat_response(tool_calls=tool_calls, thinking="provider metadata")
            return chat_response(content="Rain gardens slow runoff.")

        provider = self.provider(handle)
        schema = {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]}
        tools = [ToolDefinition(name="lookup", description="Find a topic.", parameters=schema)]
        messages = [LLMMessage(role=LLMRole.SYSTEM, content="Use the tool."), user_message()]
        response = await provider.generate(LLMRequest(messages=messages, tools=tools))

        self.assertEqual(response.message.role, LLMRole.ASSISTANT)
        self.assertIsNone(response.message.content)
        calls = response.message.tool_calls
        self.assertEqual(len(calls), 2)
        self.assertEqual(len({call.id for call in calls}), 2)
        self.assertTrue(all(call.id for call in calls))
        self.assertEqual([call.name for call in calls], ["lookup", "lookup"])
        self.assertEqual([call.arguments for call in calls], [{"topic": "rain gardens"}, {"topic": "آب باران"}])

        results = [
            LLMMessage(role=LLMRole.TOOL, tool_call_id=call.id, tool_name=call.name, content=f"result-{i}")
            for i, call in enumerate(calls)
        ]
        final = await provider.generate(LLMRequest(messages=[*messages, response.message, *results], tools=tools))

        self.assertEqual(final.message.content, "Rain gardens slow runoff.")
        self.assertEqual(final.message.tool_calls, [])
        self.assertEqual(payloads[0], {
            "model": "test-model:latest",
            "stream": False,
            "messages": [
                {"role": "system", "content": "Use the tool."},
                {"role": "user", "content": "How do rain gardens work?"},
            ],
            "tools": [{"type": "function", "function": {
                "name": "lookup", "description": "Find a topic.", "parameters": schema,
            }}],
        })
        self.assertEqual(payloads[1], {
            **payloads[0],
            "messages": [
                *payloads[0]["messages"],
                {"role": "assistant", "content": "", "tool_calls": tool_calls},
                {"role": "tool", "content": "result-0", "tool_name": "lookup"},
                {"role": "tool", "content": "result-1", "tool_name": "lookup"},
            ],
        })

    async def test_plain_text_and_nullable_tool_calls(self) -> None:
        def handle(request: httpx.Request) -> httpx.Response:
            self.assertNotIn("tools", json.loads(request.content))
            return chat_response(content="پاسخ", tool_calls=None)

        result = await self.provider(handle).generate(LLMRequest(messages=[user_message()]))
        self.assertEqual(result.message.content, "پاسخ")
        self.assertEqual(result.message.tool_calls, [])

    async def test_http_errors_keep_status_without_retries_or_response_body(self) -> None:
        for status in (307, 404, 429, 503):
            with self.subTest(status=status):
                attempts = []

                def handle(request: httpx.Request) -> httpx.Response:
                    attempts.append(request)
                    return httpx.Response(
                        status, json={"error": "sensitive response body"}, headers={"Location": "/other"},
                    )

                with self.assertRaises(OllamaHTTPError) as caught:
                    await self.provider(handle).generate(LLMRequest(messages=[user_message()]))
                self.assertEqual(caught.exception.status_code, status)
                self.assertNotIn("sensitive response body", str(caught.exception))
                self.assertEqual(len(attempts), 1)

    async def test_invalid_responses(self) -> None:
        bad_responses = {
            "invalid JSON": httpx.Response(200, content=b"not JSON"),
            "no envelope": httpx.Response(200, json={}),
            "error envelope": httpx.Response(200, json={"error": "unknown"}),
            "not finished": httpx.Response(200, json={"done": False, "message": {"role": "assistant", "content": "partial"}}),
            "wrong role": chat_response(role="user", content="wrong"),
            "missing content and calls": chat_response(),
            "invalid content": chat_response(content=42),
            "invalid arguments": chat_response(tool_calls=[{"function": {"name": "lookup", "arguments": "{}"}}]),
            "empty tool name": chat_response(tool_calls=[{"function": {"name": "", "arguments": {}}}]),
        }
        for case, reply in bad_responses.items():
            with self.subTest(case=case), self.assertRaises(OllamaResponseError):
                await self.provider(lambda _: reply).generate(LLMRequest(messages=[user_message()]))

    async def test_transport_error_mapping(self) -> None:
        for failure, expected_error in (
            (httpx.ConnectError, OllamaConnectionError),
            (httpx.ReadTimeout, OllamaTimeoutError),
        ):
            with self.subTest(failure=failure), self.assertRaises(expected_error):
                def handle(request: httpx.Request) -> httpx.Response:
                    raise failure("transport failure", request=request)

                await self.provider(handle).generate(LLMRequest(messages=[user_message()]))

    async def test_provider_deadline_cancels_http_exchange(self) -> None:
        finished = asyncio.Event()

        async def handle(_: httpx.Request) -> httpx.Response:
            try:
                await asyncio.Future()
            finally:
                finished.set()

        with self.assertRaises(OllamaTimeoutError):
            await self.provider(handle, timeout=0.1).generate(LLMRequest(messages=[user_message()]))
        self.assertTrue(finished.is_set())

    async def test_external_cancellation_is_not_mapped_to_provider_error(self) -> None:
        started = asyncio.Event()

        async def handle(_: httpx.Request) -> httpx.Response:
            started.set()
            await asyncio.Future()

        provider = self.provider(handle)
        task = asyncio.create_task(provider.generate(LLMRequest(messages=[user_message()])))
        try:
            await asyncio.wait_for(started.wait(), timeout=1)
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task


class OllamaConfigurationTests(TestCase):
    def test_rejects_invalid_configuration(self) -> None:
        for model, settings in (
            (" ", {}),
            ("demo", {"timeout_seconds": 0}),
            ("demo", {"timeout_seconds": float("inf")}),
            ("demo", {"timeout_seconds": float("nan")}),
            ("demo", {"base_url": "localhost:11434"}),
            ("demo", {"base_url": "ftp://localhost"}),
            ("demo", {"base_url": "http://user:password@localhost"}),
            ("demo", {"base_url": "http://localhost?query=1"}),
            ("demo", {"base_url": "http://localhost#fragment"}),
        ):
            with self.subTest(model=model, settings=settings), self.assertRaises(ValueError):
                OllamaLLMProvider(model, **settings)
