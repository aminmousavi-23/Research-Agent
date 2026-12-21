"""Async adapter for Ollama's native, non-streaming chat API."""

import asyncio
import math
from typing import Any, Literal
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ...domain.llm import LLMMessage, LLMRequest, LLMResponse, LLMRole, ToolCall

DEFAULT_OLLAMA_MODEL = "llama3.2:3b"
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"


class OllamaError(Exception):
    """Base error for failed Ollama requests."""


class OllamaConnectionError(OllamaError):
    """The HTTP exchange failed at the transport layer."""


class OllamaTimeoutError(OllamaError):
    """The provider deadline or an HTTP timeout elapsed."""


class OllamaHTTPError(OllamaError):
    """Ollama returned a non-successful HTTP status."""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f"Ollama /api/chat returned HTTP {status_code}.")


class OllamaResponseError(OllamaError):
    """Ollama returned an invalid or incomplete chat response."""


class _Function(BaseModel):
    model_config = ConfigDict(strict=True)

    name: str = Field(min_length=1)
    arguments: dict[str, Any]


class _ToolCall(BaseModel):
    function: _Function


class _AssistantMessage(BaseModel):
    model_config = ConfigDict(strict=True)

    role: Literal["assistant"]
    content: str | None = None
    tool_calls: list[_ToolCall] | None = None


class _ChatResponse(BaseModel):
    model_config = ConfigDict(strict=True)

    done: Literal[True]
    message: _AssistantMessage
    error: None = None


class OllamaLLMProvider:
    """Stateless provider; optionally uses a caller-owned async HTTP client."""

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        *,
        base_url: str = DEFAULT_OLLAMA_HOST,
        timeout_seconds: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("An Ollama model name is required.")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Ollama timeout_seconds must be finite and positive.")
        url = httpx.URL(base_url)
        normalized = str(url)
        if (
            url.scheme not in {"http", "https"}
            or not url.host
            or url.userinfo
            or "?" in normalized
            or "#" in normalized
        ):
            raise ValueError("Use an absolute HTTP(S) Ollama base URL without credentials, query, or fragment.")
        self._model = model.strip()
        self._chat_url = normalized.rstrip("/") + "/api/chat"
        self._timeout = timeout_seconds
        self._client = client

    async def generate(self, request: LLMRequest) -> LLMResponse:
        payload = {
            "model": self._model,
            "stream": False,
            "messages": [self._encode_message(message) for message in request.messages],
        }
        if request.tools:
            payload["tools"] = [
                {"type": "function", "function": tool.model_dump(mode="json")}
                for tool in request.tools
            ]

        try:
            async with asyncio.timeout(self._timeout):
                if self._client is None:
                    async with httpx.AsyncClient(trust_env=False) as client:
                        response = await self._post(client, payload)
                else:
                    response = await self._post(self._client, payload)
        except (TimeoutError, httpx.TimeoutException):
            raise OllamaTimeoutError("Ollama /api/chat timed out.") from None
        except httpx.RequestError:
            raise OllamaConnectionError("Could not complete the Ollama HTTP request.") from None

        if not response.is_success:
            raise OllamaHTTPError(response.status_code)

        try:
            message = _ChatResponse.model_validate_json(response.content).message
            return LLMResponse(message=LLMMessage(
                role=LLMRole.ASSISTANT,
                content=message.content,
                tool_calls=[
                    ToolCall(
                        id=f"ollama-{uuid4().hex}",
                        name=call.function.name,
                        arguments=call.function.arguments,
                    )
                    for call in (message.tool_calls or [])
                ],
            ))
        except ValidationError:
            raise OllamaResponseError(
                "Ollama did not return a valid completed assistant message."
            ) from None

    async def _post(
        self, client: httpx.AsyncClient, payload: dict[str, Any],
    ) -> httpx.Response:
        return await client.post(
            self._chat_url,
            json=payload,
            timeout=self._timeout,
            follow_redirects=False,
        )

    @staticmethod
    def _encode_message(message: LLMMessage) -> dict[str, Any]:
        encoded: dict[str, Any] = {
            "role": message.role.value,
            "content": message.content if message.content is not None else "",
        }
        if message.tool_calls:
            encoded["tool_calls"] = [
                {"function": call.model_dump(mode="json", include={"name", "arguments"})}
                for call in message.tool_calls
            ]
        if message.role == LLMRole.TOOL:
            # Native Ollama uses tool names and ordered history, not application IDs.
            encoded["tool_name"] = message.tool_name
        return encoded
