from typing import Protocol

from pydantic import HttpUrl

from .llm import LLMRequest, LLMResponse
from .models import SearchResponse, SourceDocument


class SearchProviderError(Exception):
    """An expected search failure that should not be immediately retried."""


class TransientSearchError(SearchProviderError):
    """An expected search failure eligible for the agent's retry policy."""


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
