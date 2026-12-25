import json

import pytest
from pydantic import ValidationError

from research_agent.application.tools import RunMetrics, WikipediaToolFactory
from research_agent.domain.contracts import TransientSearchError
from research_agent.domain.models import SearchResponse, SearchResult
from research_agent.domain.policies import ResearchRunLimits, RetryPolicy


class FakeSearch:
    def __init__(self, replies: list[object]) -> None:
        self.replies = replies
        self.calls = 0

    async def search(self, query: str, *, limit: int) -> SearchResponse:
        self.calls += 1
        value = self.replies.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


def response(*ids: str) -> SearchResponse:
    return SearchResponse(
        query="rain garden",
        results=[
            SearchResult(source_id=item, title=item, url=f"https://example.org/{item}")
            for item in ids
        ],
    )


@pytest.mark.asyncio
async def test_transient_search_failure_is_retried_and_counted() -> None:
    provider = FakeSearch([TransientSearchError("temporary"), response("one")])
    metrics = RunMetrics()
    tool = WikipediaToolFactory(
        provider, ResearchRunLimits(), metrics, RetryPolicy(max_retries=1, initial_delay_seconds=0)
    ).build()
    result = json.loads(await tool.ainvoke({"query": "rain garden"}))
    assert result["results"][0]["source_id"] == "one"
    assert provider.calls == 2
    assert metrics.tool_retry_count == 1
    assert metrics.search_call_count == 1


@pytest.mark.asyncio
async def test_source_budget_deduplicates_and_truncates() -> None:
    provider = FakeSearch([response("same"), response("same", "third")])
    metrics = RunMetrics()
    limits = ResearchRunLimits(max_sources=2, max_search_calls=2)
    tool = WikipediaToolFactory(
        provider, limits, metrics, RetryPolicy(max_retries=0, initial_delay_seconds=0)
    ).build()
    first = json.loads(await tool.ainvoke({"query": "rain garden"}))
    second = json.loads(await tool.ainvoke({"query": "rain garden"}))
    assert [item["source_id"] for item in first["results"]] == ["same"]
    assert [item["source_id"] for item in second["results"]] == ["third"]
    assert metrics.source_count == 2
    assert metrics.search_call_count == 2


@pytest.mark.asyncio
async def test_search_call_budget_returns_structured_error() -> None:
    provider = FakeSearch([response("one")])
    metrics = RunMetrics()
    tool = WikipediaToolFactory(
        provider,
        ResearchRunLimits(max_search_calls=1),
        metrics,
        RetryPolicy(max_retries=0, initial_delay_seconds=0),
    ).build()
    await tool.ainvoke({"query": "rain garden"})
    payload = json.loads(await tool.ainvoke({"query": "another garden"}))
    assert payload["error"]["type"] == "search_call_limit_reached"
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_invalid_tool_arguments_never_call_provider() -> None:
    provider = FakeSearch([response("one")])
    tool = WikipediaToolFactory(provider, ResearchRunLimits(), RunMetrics()).build()
    with pytest.raises(ValidationError):
        await tool.ainvoke({"query": "x", "unexpected": "value"})
    assert provider.calls == 0


@pytest.mark.asyncio
async def test_retry_exhaustion_returns_structured_error() -> None:
    provider = FakeSearch([TransientSearchError("temporary"), TransientSearchError("temporary")])
    metrics = RunMetrics()
    tool = WikipediaToolFactory(
        provider,
        ResearchRunLimits(),
        metrics,
        RetryPolicy(max_retries=1, initial_delay_seconds=0),
    ).build()
    payload = json.loads(await tool.ainvoke({"query": "rain garden"}))
    assert payload["error"]["type"] == "tool_retry_exhausted"
    assert provider.calls == 2
    assert metrics.tool_retry_count == 1
