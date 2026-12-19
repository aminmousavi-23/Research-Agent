from typing import Protocol
from pydantic import HttpUrl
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
    async def read(
            self,
            url: HttpUrl,
    ) -> SourceDocument:
        ...
