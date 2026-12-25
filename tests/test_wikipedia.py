import httpx
import pytest

from research_agent.infrastructure.wikipedia import WikipediaSearchProvider


@pytest.mark.asyncio
async def test_search_maps_mediawiki_results_and_strips_markup() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "fa.wikipedia.org"
        assert request.url.params["srsearch"] == "rain gardens"
        return httpx.Response(
            200,
            json={
                "continue": {"sroffset": 1},
                "query": {
                    "search": [
                        {
                            "pageid": 7,
                            "title": "Rain garden",
                            "snippet": '<span class="searchmatch">Rain</span> &amp; water',
                        }
                    ]
                },
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = WikipediaSearchProvider("fa", client=client)
    try:
        result = await provider.search(" rain gardens ", limit=1)
    finally:
        await client.aclose()
    assert result.limit_reached is True
    assert result.results[0].source_id == "wikipedia:fa:7"
    assert result.results[0].snippet == "Rain & water"
    assert str(result.results[0].url).startswith("https://fa.wikipedia.org/wiki/")


@pytest.mark.asyncio
async def test_provider_returns_safe_error_for_bad_http_status() -> None:
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(403)))
    try:
        with pytest.raises(Exception, match="HTTP 403"):
            await WikipediaSearchProvider(client=client).search("rain garden", limit=2)
    finally:
        await client.aclose()


def test_invalid_language_is_rejected() -> None:
    with pytest.raises(ValueError):
        WikipediaSearchProvider("en.wikipedia.org")
