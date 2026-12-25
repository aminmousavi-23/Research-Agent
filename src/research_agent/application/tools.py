import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from research_agent.domain.contracts import (
    SearchProvider,
    SearchProviderError,
    TransientSearchError,
)
from research_agent.domain.models import SearchResponse, SearchResult
from research_agent.domain.policies import ResearchRunLimits, RetryPolicy


class SearchArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    query: str = Field(
        min_length=3, max_length=300, description="A concise Wikipedia article search query."
    )
    limit: int = Field(default=5, ge=1, le=10)


@dataclass
class RunMetrics:
    iteration_count: int = 0
    search_call_count: int = 0
    tool_attempt_count: int = 0
    tool_retry_count: int = 0
    correction_attempt_count: int = 0
    correction_succeeded: bool = False
    uncertainty_retrieval_count: int = 0
    search_queries: list[str] = field(default_factory=list)
    search_results: list[Any] = field(default_factory=list)
    stop_reason: str | None = None

    @property
    def source_count(self) -> int:
        return len({item.source_id for item in self.search_results})


def _error(error_type: str, message: str, details: list[dict[str, Any]] | None = None) -> str:
    return json.dumps(
        {"ok": False, "error": {"type": error_type, "message": message, "details": details or []}},
        ensure_ascii=False,
    )


class WikipediaToolFactory:
    """Create a LangChain StructuredTool with per-run budgets and retry policy."""

    def __init__(
        self,
        provider: SearchProvider,
        limits: ResearchRunLimits,
        metrics: RunMetrics,
        retry: RetryPolicy | None = None,
    ) -> None:
        self.provider = provider
        self.limits = limits
        self.metrics = metrics
        self.retry = retry or RetryPolicy()

    def build(self) -> BaseTool:
        async def search(query: str, limit: int = 5) -> str:
            args = SearchArguments(query=query, limit=limit)
            metrics = self.metrics
            if metrics.search_call_count >= self.limits.max_search_calls:
                return _error(
                    "search_call_limit_reached",
                    "The maximum number of search calls has been reached.",
                )
            if metrics.source_count >= self.limits.max_sources:
                return _error(
                    "source_limit_reached", "The maximum number of unique sources has been reached."
                )
            metrics.search_call_count += 1
            delay = min(self.retry.initial_delay_seconds, self.retry.max_delay_seconds)
            response: SearchResponse | None = None
            for attempt in range(self.retry.max_retries + 1):
                metrics.tool_attempt_count += 1
                try:
                    async with asyncio.timeout(self.retry.tool_timeout_seconds):
                        response = await self.provider.search(args.query, limit=args.limit)
                    break
                except (TransientSearchError, TimeoutError, ConnectionError):
                    if attempt >= self.retry.max_retries:
                        return _error(
                            "tool_retry_exhausted", f"Search failed after {attempt + 1} attempts."
                        )
                    metrics.tool_retry_count += 1
                    if delay:
                        await asyncio.sleep(delay)
                    delay = min(delay * self.retry.backoff_multiplier, self.retry.max_delay_seconds)
                except SearchProviderError as exc:
                    return _error("search_unavailable", str(exc))
            if response is None:
                return _error("search_unavailable", "Search returned no result.")
            known = {item.source_id for item in metrics.search_results}
            capacity = max(0, self.limits.max_sources - len(known))
            accepted: list[SearchResult] = []
            truncated = False
            for item in response.results:
                if item.source_id in known:
                    continue
                if len(accepted) >= capacity:
                    truncated = True
                    continue
                known.add(item.source_id)
                accepted.append(item)
            metrics.search_results.extend(accepted)
            if response.query not in metrics.search_queries:
                metrics.search_queries.append(response.query)
            return SearchResponse(
                query=response.query,
                results=accepted,
                limit_reached=response.limit_reached
                or truncated
                or metrics.source_count >= self.limits.max_sources,
            ).model_dump_json()

        return StructuredTool.from_function(
            name="search",
            description=(
                "Search Wikipedia articles. Returns titles, source IDs, URLs and short excerpts."
            ),
            coroutine=search,
            args_schema=SearchArguments,
        )


def validate_tool_set(tools: list[BaseTool]) -> list[BaseTool]:
    names = [tool.name for tool in tools]
    if any(not name.strip() for name in names):
        raise ValueError("Tool names cannot be empty.")
    if len(names) != len(set(names)):
        raise ValueError("Tool names must be unique.")
    return tools
