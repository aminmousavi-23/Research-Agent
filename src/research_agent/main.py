"""Command-line composition root for LLM providers and Wikipedia search."""

import argparse
import asyncio
import sys
from pathlib import Path

import httpx
from pydantic import ValidationError

from .application.agent import ResearchAgent
from .application.orchestrator import ResearchOrchestrator
from .application.policies import ResearchRunLimits
from .application.tools import ToolDispatcher
from .config import Settings
from .domain.contracts import LLMProvider
from .domain.models import ResearchReport, ResearchRequest
from .infrastructure.llm.ollama import OllamaError, OllamaLLMProvider
from .infrastructure.llm.openai_compatible import OpenAICompatibleError, OpenAICompatibleLLMProvider
from .infrastructure.researcher.search_tool import SearchTool
from .infrastructure.researcher.wikipedia import WikipediaSearchProvider


def _build_llm(settings: Settings) -> LLMProvider:
    if settings.provider == "local":
        return OllamaLLMProvider(settings.model, base_url=settings.base_url, timeout_seconds=120)
    if settings.api_key is None:
        raise ValueError("Set OPENAI_API_KEY for the OpenAI-compatible API.")
    return OpenAICompatibleLLMProvider(
        settings.model, base_url=settings.base_url, api_key=settings.api_key.get_secret_value(),
    )


async def _run_research(
    settings: Settings, request: ResearchRequest, *, wiki_language: str,
) -> ResearchReport:
    llm = _build_llm(settings)
    headers = {"user_agent": settings.wikipedia_user_agent} if settings.wikipedia_user_agent else {}
    search = WikipediaSearchProvider(wiki_language, **headers)
    agent = ResearchAgent(llm, ToolDispatcher([SearchTool(search)]))
    orchestrator = ResearchOrchestrator(agent, ResearchRunLimits(max_execution_seconds=240))
    return await orchestrator.run(request)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Research a question using a configured LLM and Wikipedia.")
    parser.add_argument("question", help="Question to research (wrap in quotes).")
    parser.add_argument("--env-file", type=Path, help="Configuration file (default: .env in the current directory).")
    parser.add_argument("--model", help="Override the configured model for this run.")
    parser.add_argument("--ollama-host", help="Override the base URL for local Ollama.")
    parser.add_argument("--wiki-language", default="en", help="Wikipedia edition, e.g. en or fa.")
    parser.add_argument("--report-language", default="English", help="Language of the generated report.")
    args = parser.parse_args(argv)
    try:
        request = ResearchRequest(question=args.question.strip(), preferred_language=args.report_language)
    except ValidationError:
        parser.error("question must contain at least five characters")

    try:
        settings = Settings.load(args.env_file, model_override=args.model, ollama_host_override=args.ollama_host)
        report = asyncio.run(_run_research(settings, request, wiki_language=args.wiki_language))
    except httpx.InvalidURL:
        print("Research failed: Invalid provider base URL.", file=sys.stderr)
        return 1
    except (OllamaError, OpenAICompatibleError, ValueError) as exc:
        print(f"Research failed: {exc}", file=sys.stderr)
        return 1
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
