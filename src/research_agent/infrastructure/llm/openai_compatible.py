"""Async adapter for the OpenAI-compatible Chat Completions API."""

import asyncio
import json
import math
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ...domain.llm import LLMMessage, LLMRequest, LLMResponse, LLMRole, ToolCall

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"


class OpenAICompatibleError(Exception):
    """Safe CLI diagnostic; never includes request headers or server body."""


class _Function(BaseModel):
    model_config = ConfigDict(strict=True)

    name: str = Field(min_length=1)
    arguments: str


class _Call(BaseModel):
    model_config = ConfigDict(strict=True)

    id: str = Field(min_length=1)
    type: Literal["function"]
    function: _Function


class _Message(BaseModel):
    model_config = ConfigDict(strict=True)

    role: Literal["assistant"]
    content: str | None = None
    tool_calls: list[_Call] | None = None


class _Choice(BaseModel):
    message: _Message


class _Completion(BaseModel):
    choices: list[_Choice] = Field(min_length=1)


class OpenAICompatibleLLMProvider:
    """Chat Completions provider with native function calling and bearer auth."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        timeout_seconds: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("An OpenAI-compatible model name is required.")
        if not api_key or any(not 33 <= ord(char) <= 126 for char in api_key):
            raise ValueError("OPENAI_API_KEY must be a non-empty bearer token without whitespace.")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("OpenAI-compatible timeout must be finite and positive.")
        try:
            url = httpx.URL(base_url)
        except (httpx.InvalidURL, ValueError):
            raise ValueError("OPENAI_BASE_URL is not a valid URL.") from None
        normalized = str(url)
        if (
            not url.host or url.userinfo or "?" in normalized or "#" in normalized
            or not (url.scheme == "https" or (
                url.scheme == "http" and url.host in {"localhost", "127.0.0.1", "::1"}
            ))
        ):
            raise ValueError("OPENAI_BASE_URL must use HTTPS (HTTP allowed on loopback only), "
                             "without credentials, query, or fragment.")
        self._url = normalized.rstrip("/") + "/chat/completions"
        self._model = model.strip()
        self._api_key = api_key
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
            raise OpenAICompatibleError("OpenAI-compatible chat request timed out.") from None
        except httpx.RequestError:
            raise OpenAICompatibleError("Could not complete the OpenAI-compatible HTTP request.") from None
        if not response.is_success:
            raise OpenAICompatibleError(f"OpenAI-compatible chat endpoint returned HTTP {response.status_code}.")
        try:
            message = _Completion.model_validate_json(response.content).choices[0].message
            calls = []
            seen_ids = set()
            for call in message.tool_calls or []:
                arguments = json.loads(call.function.arguments)
                if not isinstance(arguments, dict) or call.id in seen_ids:
                    raise ValueError("Invalid tool arguments or duplicate tool call ID.")
                seen_ids.add(call.id)
                calls.append(ToolCall(id=call.id, name=call.function.name, arguments=arguments))
            return LLMResponse(message=LLMMessage(
                role=LLMRole.ASSISTANT, content=message.content, tool_calls=calls,
            ))
        except (ValueError, ValidationError, RecursionError):
            raise OpenAICompatibleError("OpenAI-compatible API returned an invalid assistant message.") from None

    async def _post(self, client: httpx.AsyncClient, payload: dict[str, Any]) -> httpx.Response:
        return await client.post(
            self._url,
            headers={"Authorization": f"Bearer {self._api_key}"},
            json=payload,
            timeout=self._timeout,
            follow_redirects=False,
        )

    @staticmethod
    def _encode_message(message: LLMMessage) -> dict[str, Any]:
        encoded: dict[str, Any] = {"role": message.role.value, "content": message.content}
        if message.tool_calls:
            encoded["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False)},
                }
                for call in message.tool_calls
            ]
        if message.role == LLMRole.TOOL:
            encoded["tool_call_id"] = message.tool_call_id
        return encoded
