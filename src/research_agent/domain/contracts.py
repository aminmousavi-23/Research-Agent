from typing import Protocol

from pydantic import HttpUrl

from .llm import LLMRequest, LLMResponse
from .models import SearchResponse, SourceDocument


class SearchProvider(Protocol):
    async def search(
            self,
            query: str,
            *,
            limit: int,
    ) -> SearchResponse:
        ...


class PageReader(Protocol):
    async def read(self, url: HttpUrl) -> SourceDocument:
        ...


class LLMProvider(Protocol):
    async def generate(self, request: LLMRequest) -> LLMResponse:
        ...
