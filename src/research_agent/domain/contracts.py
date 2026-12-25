from typing import Protocol

from .models import SearchResponse


class SearchProviderError(Exception):
    """Expected search-provider failure."""


class TransientSearchError(SearchProviderError):
    """Search-provider failure that may succeed on a later attempt."""


class SearchProvider(Protocol):
    async def search(self, query: str, *, limit: int) -> SearchResponse: ...
