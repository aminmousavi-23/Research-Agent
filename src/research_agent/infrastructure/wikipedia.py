import asyncio
import math
import re
from html.parser import HTMLParser
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, TypeAdapter, ValidationError

from research_agent.domain.contracts import SearchProviderError, TransientSearchError
from research_agent.domain.models import SearchResponse, SearchResult


class _SnippetText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    @classmethod
    def extract(cls, markup: str) -> str | None:
        parser = cls()
        parser.feed(markup)
        parser.close()
        return " ".join("".join(parser.parts).split())[:500] or None


class _Hit(BaseModel):
    model_config = ConfigDict(strict=True)
    pageid: int = Field(gt=0)
    title: str = Field(min_length=1)
    snippet: str = ""


class _Query(BaseModel):
    search: list[_Hit]


class _SearchReply(BaseModel):
    query: _Query
    continuation: dict[str, str | int] | None = Field(default=None, alias="continue")
    error: None = None


class WikipediaSearchProvider:
    """Search one Wikipedia edition without following article URLs."""

    def __init__(
        self,
        language: str = "en",
        *,
        timeout_seconds: float = 8.0,
        user_agent: str = "research_agent/0.2 (Wikipedia research)",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        language = language.strip().lower()
        if not re.fullmatch(r"[a-z]{2,12}(?:-[a-z0-9]{1,12}){0,3}", language):
            raise ValueError("Use a Wikipedia language code such as en or fa.")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Wikipedia timeout must be finite and positive.")
        if not user_agent.strip() or any(not 32 <= ord(c) <= 126 for c in user_agent):
            raise ValueError("Use a non-empty ASCII Wikipedia User-Agent.")
        self.language = language
        self.origin = f"https://{language}.wikipedia.org"
        self.timeout = timeout_seconds
        self.headers = {"User-Agent": user_agent, "Accept": "application/json"}
        self.client = client

    async def search(self, query: str, *, limit: int) -> SearchResponse:
        query = query.strip()
        if not 3 <= len(query) <= 300 or not 1 <= limit <= 10:
            raise ValueError("Search requires a 3–300 character query and limit 1–10.")
        params: dict[str, str | int] = {
            "action": "query",
            "list": "search",
            "format": "json",
            "formatversion": "2",
            "srsearch": query,
            "srlimit": limit,
            "srnamespace": 0,
            "srprop": "snippet",
        }
        try:
            async with asyncio.timeout(self.timeout):
                if self.client is None:
                    async with httpx.AsyncClient(trust_env=False) as client:
                        reply = await self._get(client, params)
                else:
                    reply = await self._get(self.client, params)
        except (TimeoutError, httpx.TransportError):
            raise TransientSearchError("Could not complete the Wikipedia HTTP request.") from None
        except httpx.RequestError:
            raise SearchProviderError("Could not read the Wikipedia HTTP response.") from None
        if reply.status_code in {408, 500, 502, 503, 504} and "Retry-After" not in reply.headers:
            raise TransientSearchError(f"Wikipedia returned HTTP {reply.status_code}.")
        if not reply.is_success:
            raise SearchProviderError(f"Wikipedia returned HTTP {reply.status_code}.")
        try:
            data = _SearchReply.model_validate_json(reply.content)
            results = [
                SearchResult(
                    source_id=f"wikipedia:{self.language}:{hit.pageid}",
                    title=hit.title,
                    url=TypeAdapter(HttpUrl).validate_python(
                        f"{self.origin}/wiki/{quote(hit.title.replace(' ', '_'), safe='')}"
                    ),
                    snippet=_SnippetText.extract(hit.snippet),
                )
                for hit in data.query.search[:limit]
            ]
        except ValidationError:
            raise SearchProviderError("Wikipedia did not return valid search results.") from None
        return SearchResponse(
            query=query,
            results=results,
            limit_reached=bool(data.continuation) or len(data.query.search) > limit,
        )

    async def _get(self, client: httpx.AsyncClient, params: dict[str, str | int]) -> httpx.Response:
        return await client.get(
            f"{self.origin}/w/api.php",
            params=params,
            headers=self.headers,
            timeout=self.timeout,
            follow_redirects=False,
        )
