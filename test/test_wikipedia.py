"""Search adapter tests, plus an opt-in research run with live search."""

import json
import os
from unittest import IsolatedAsyncioTestCase, skipUnless

import httpx

from research_agent.application.agent import ResearchAgent
from research_agent.application.orchestrator import ResearchOrchestrator
from research_agent.application.policies import ResearchRunLimits, RetryPolicy
from research_agent.application.tools import ToolDispatcher
from research_agent.domain.contracts import SearchProviderError
from research_agent.domain.llm import LLMRequest, LLMResponse, LLMRole, ToolCall
from research_agent.domain.models import ResearchStatus, SearchResponse
from research_agent.infrastructure.researcher.search_tool import SearchTool
from research_agent.infrastructure.researcher.wikipedia import WikipediaSearchProvider
from test.test_integration import answer, request, tool_call


class CiteFirstResultLLM:
    """Script one search, then build a test report from what the agent receives."""

    observed: SearchResponse | None = None

    async def generate(self, llm_request: LLMRequest) -> LLMResponse:
        last = llm_request.messages[-1]
        if last.role == LLMRole.USER and len(llm_request.messages) == 2:
            return LLMResponse(message=tool_call("lookup", query="rain garden", limit=2))
        if last.role != LLMRole.TOOL:
            raise AssertionError("Expected a search tool result")
        self.observed = SearchResponse.model_validate_json(last.content)
        if not self.observed.results:
            raise AssertionError("Expected at least one source")
        return LLMResponse(message=answer(self.observed.results[0]))


def orchestrate(llm, provider) -> ResearchOrchestrator:
    agent = ResearchAgent(
        llm, ToolDispatcher([SearchTool(provider)]),
        retry_policy=RetryPolicy(max_retries=1, initial_delay_seconds=0, tool_timeout_seconds=12),
    )
    return ResearchOrchestrator(agent, ResearchRunLimits(max_search_calls=1, max_iterations=2))


class WikipediaSearchTests(IsolatedAsyncioTestCase):
    def provider(self, handler, *, language: str = "en") -> WikipediaSearchProvider:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(client.aclose)
        return WikipediaSearchProvider(language, client=client)

    async def test_mapping_params_markup_and_limit(self) -> None:
        title = "آب & خاک"

        def handle(req: httpx.Request) -> httpx.Response:
            self.assertEqual(req.method, "GET")
            self.assertEqual(req.url.host, "fa.wikipedia.org")
            self.assertEqual(req.url.path, "/w/api.php")
            self.assertEqual(req.url.params["srsearch"], "باغ باران & خاک")
            self.assertEqual(req.url.params["srlimit"], "1")
            self.assertEqual(req.url.params["srnamespace"], "0")
            self.assertIn("research-agent/", req.headers["User-Agent"])
            return httpx.Response(200, json={
                "continue": {"sroffset": 1, "continue": "-||"},
                "query": {"search": [{
                    "title": title, "pageid": 23,
                    "snippet": ' <span class="searchmatch">آب</span> &amp; خاک\n ',
                }]},
            })

        result = await self.provider(handle, language="fa").search("  باغ باران & خاک ", limit=1)
        self.assertEqual(result.query, "باغ باران & خاک")
        self.assertTrue(result.limit_reached)
        self.assertEqual(len(result.results), 1)
        page = result.results[0]
        self.assertEqual(page.source_id, "wikipedia:fa:23")
        self.assertEqual(page.title, title)
        self.assertIn("_%26_", page.url.path)
        self.assertEqual(page.snippet, "آب & خاک")

    async def test_empty_results(self) -> None:
        provider = self.provider(lambda _: httpx.Response(200, json={"query": {"search": []}}))
        result = await provider.search("no matching article", limit=1)
        self.assertEqual(result.results, [])
        self.assertFalse(result.limit_reached)

    async def test_non_retryable_http_and_protocol_errors_reach_tool_as_structured_output(self) -> None:
        for reply in (
            httpx.Response(429),
            httpx.Response(503, headers={"Retry-After": "60"}),
            httpx.Response(403),
            httpx.Response(200, json={"error": {"code": "badrequest"}}),
            httpx.Response(200, json={"query": {"search": [{"pageid": "23", "title": "bad ID"}]}}),
            httpx.Response(200, text="not JSON"),
        ):
            with self.subTest(status=reply.status_code):
                dispatcher = ToolDispatcher([SearchTool(self.provider(lambda _: reply))])
                call = ToolCall(id="1", name="search", arguments={"query": "rain gardens"})
                result = json.loads(await dispatcher.execute(call))
                self.assertEqual(result["error"]["type"], "search_unavailable")

    async def test_arguments_validated_before_http(self) -> None:
        def handle(_: httpx.Request) -> httpx.Response:
            self.fail("Invalid arguments must not reach Wikipedia")

        dispatcher = ToolDispatcher([SearchTool(self.provider(handle))])
        for arguments in ({"query": "   "}, {"query": "rain garden", "limit": 11}, {"query": "rain garden", "limit": "2"}):
            with self.subTest(arguments=arguments):
                call = ToolCall(id="1", name="search", arguments=arguments)
                outcome = json.loads(await dispatcher.execute(call))
                self.assertEqual(outcome["error"]["type"], "invalid_arguments")
        with self.assertRaises(ValueError):
            WikipediaSearchProvider("en.wikipedia.org")

    async def test_transient_failure_retried_then_source_reaches_orchestrated_report(self) -> None:
        attempts = []

        def handle(req: httpx.Request) -> httpx.Response:
            attempts.append(req)
            if len(attempts) == 1:
                return httpx.Response(503)
            return httpx.Response(200, json={"query": {"search": [
                {"title": "Rain garden", "pageid": 3637477, "snippet": "Rain gardens absorb runoff."},
            ]}})

        llm = CiteFirstResultLLM()
        report = await orchestrate(llm, self.provider(handle)).run(request())
        self.assertEqual(len(attempts), 2)
        self.assertEqual(report.status, ResearchStatus.COMPLETED)
        self.assertEqual(report.sources[0].source_id, "wikipedia:en:3637477")
        self.assertEqual(report.findings[0].citations[0].source_id, report.sources[0].source_id)
        self.assertEqual(llm.observed.results[0].snippet, "Rain gardens absorb runoff.")


@skipUnless(os.getenv("RUN_WIKIPEDIA_SMOKE") == "1", "set RUN_WIKIPEDIA_SMOKE=1 for live Wikipedia search")
class LiveWikipediaSearchTests(IsolatedAsyncioTestCase):
    async def test_live_search_through_agent_with_scripted_llm(self) -> None:
        settings = {"user_agent": value} if (value := os.getenv("WIKIPEDIA_USER_AGENT")) else {}
        llm = CiteFirstResultLLM()
        report = await orchestrate(llm, WikipediaSearchProvider(**settings)).run(request())
        self.assertEqual(report.status, ResearchStatus.COMPLETED)
        self.assertGreaterEqual(len(llm.observed.results), 1)
        self.assertLessEqual(len(llm.observed.results), 2)
        first = llm.observed.results[0]
        self.assertEqual(first.url.host, "en.wikipedia.org")
        self.assertTrue(first.source_id.startswith("wikipedia:en:"))
        self.assertEqual(report.sources[0].url, first.url)
        self.assertEqual(report.findings[0].citations[0].source_id, first.source_id)
