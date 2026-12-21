"""Failure-path tests for the OpenAI-compatible adapter."""

from unittest import IsolatedAsyncioTestCase, TestCase

import httpx

from research_agent.domain.llm import LLMMessage, LLMRequest, LLMRole
from research_agent.infrastructure.llm.openai_compatible import (
    OpenAICompatibleError,
    OpenAICompatibleLLMProvider,
)

REQUEST = LLMRequest(messages=[LLMMessage(role=LLMRole.USER, content="Question")])


class OpenAICompatibleFailureTests(IsolatedAsyncioTestCase):
    async def test_http_failure_does_not_echo_server_body_or_follow_redirect(self) -> None:
        for status in (401, 429, 503, 307):
            with self.subTest(status=status):
                calls = []

                def handle(request: httpx.Request) -> httpx.Response:
                    calls.append(request)
                    return httpx.Response(status, text="test-secret", headers={"Location": "https://other.example/v1"})

                async with httpx.AsyncClient(transport=httpx.MockTransport(handle), follow_redirects=True) as client:
                    provider = OpenAICompatibleLLMProvider("test-model", api_key="test-secret", client=client)
                    with self.assertRaisesRegex(OpenAICompatibleError, f"HTTP {status}") as error:
                        await provider.generate(REQUEST)
                    self.assertNotIn("test-secret", str(error.exception))
                    self.assertEqual(len(calls), 1)

    async def test_invalid_response_or_tool_arguments(self) -> None:
        malformed_calls = {
            "choices": [{"message": {
                "role": "assistant", "tool_calls": [{
                    "id": "test", "type": "function",
                    "function": {"name": "search", "arguments": "[]"},
                }],
            }}],
        }
        for payload in ({"choices": []}, malformed_calls):
            async with httpx.AsyncClient(transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json=payload),
            )) as client:
                provider = OpenAICompatibleLLMProvider("test-model", api_key="test-secret", client=client)
                with self.assertRaisesRegex(OpenAICompatibleError, "invalid assistant message"):
                    await provider.generate(REQUEST)

    async def test_timeout_has_safe_diagnostic(self) -> None:
        def handle(_: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("test-secret")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            provider = OpenAICompatibleLLMProvider("test-model", api_key="test-secret", client=client)
            with self.assertRaisesRegex(OpenAICompatibleError, "timed out") as error:
                await provider.generate(REQUEST)
            self.assertNotIn("test-secret", str(error.exception))


class EndpointSafetyTests(TestCase):
    def test_rejects_cleartext_remote_and_embedded_credentials(self) -> None:
        for url in ("http://api.example/v1", "https://user:pass@api.example/v1", "https://api.example/v1?key=abc"):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, "OPENAI_BASE_URL"):
                OpenAICompatibleLLMProvider("test-model", api_key="test-secret", base_url=url)
        OpenAICompatibleLLMProvider("test-model", api_key="test-secret", base_url="http://127.0.0.1:8080/v1")
