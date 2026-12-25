import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from pydantic import ValidationError

from research_agent.application.agent import ResearchAgent
from research_agent.application.orchestrator import ResearchOrchestrator
from research_agent.application.tools import RunMetrics, WikipediaToolFactory
from research_agent.config import Settings
from research_agent.domain.models import ResearchReport, ResearchRequest
from research_agent.domain.policies import ResearchRunLimits
from research_agent.infrastructure.llm import build_chat_model
from research_agent.infrastructure.wikipedia import WikipediaSearchProvider

logger = logging.getLogger("research_agent")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Research a question using a LangChain agent and Wikipedia."
    )
    parser.add_argument("question", help="Question to research (wrap in quotes).")
    parser.add_argument(
        "--env-file", type=Path, help="Settings file (default: .env in the current directory)."
    )
    parser.add_argument("--model", help="Override the configured chat model for this run.")
    parser.add_argument("--ollama-host", help="Override the local Ollama base URL.")
    parser.add_argument("--wiki-language", help="Wikipedia edition, e.g. en or fa.")
    parser.add_argument(
        "--report-language", default="English", help="Language for the final report."
    )
    parser.add_argument(
        "--include-metrics",
        action="store_true",
        help="Include execution counters in the JSON output.",
    )
    return parser


async def run_question(
    settings: Settings,
    request: ResearchRequest,
) -> tuple[ResearchReport, RunMetrics]:
    limits = ResearchRunLimits(max_execution_seconds=240)
    provider = WikipediaSearchProvider(
        settings.wikipedia_language, user_agent=settings.wikipedia_user_agent
    )
    model = build_chat_model(settings)
    metrics = RunMetrics()
    tool = WikipediaToolFactory(provider, limits, metrics).build()
    agent = ResearchAgent(model, [tool])
    result = await ResearchOrchestrator(agent, limits).run(request, metrics=metrics)
    return result.report, result.metrics


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        request = ResearchRequest(
            question=args.question.strip(), preferred_language=args.report_language
        )
        settings = Settings.load(
            args.env_file, model_override=args.model, ollama_host_override=args.ollama_host
        )
        if args.wiki_language:
            settings = settings.model_copy(update={"wikipedia_language": args.wiki_language})
        report, metrics = asyncio.run(run_question(settings, request))
    except ValidationError:
        parser.error("question must contain at least five characters")
    except (ValueError, OSError) as exc:
        logger.error("Research configuration failed: %s", exc)
        print(f"Research failed: {exc}", file=sys.stderr)
        return 1
    except (
        Exception
    ) as exc:  # Provider failures are sanitized by the integration layer where possible.
        logger.error("Research run failed (%s).", type(exc).__name__)
        print(f"Research failed: {type(exc).__name__}.", file=sys.stderr)
        return 1
    payload = report.model_dump(mode="json")
    if args.include_metrics:
        payload["execution"] = {
            "stop_reason": metrics.stop_reason,
            "iteration_count": metrics.iteration_count,
            "search_call_count": metrics.search_call_count,
            "source_count": metrics.source_count,
            "tool_attempt_count": metrics.tool_attempt_count,
            "tool_retry_count": metrics.tool_retry_count,
            "correction_attempt_count": metrics.correction_attempt_count,
            "uncertainty_retrieval_count": metrics.uncertainty_retrieval_count,
        }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0
