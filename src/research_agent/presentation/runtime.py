"""Shared presentation composition for CLI and Streamlit runs."""

from research_agent.application.agent import ResearchAgent
from research_agent.application.orchestrator import ResearchOrchestrator
from research_agent.application.tools import RunMetrics, WikipediaToolFactory
from research_agent.config import Settings
from research_agent.domain.models import ResearchReport, ResearchRequest
from research_agent.domain.policies import ResearchRunLimits
from research_agent.infrastructure.llm import build_chat_model
from research_agent.infrastructure.wikipedia import WikipediaSearchProvider


async def run_research(
    settings: Settings,
    request: ResearchRequest,
    *,
    limits: ResearchRunLimits | None = None,
    metrics: RunMetrics | None = None,
) -> tuple[ResearchReport, RunMetrics]:
    """Compose configured dependencies and run one bounded research request."""

    run_limits = limits or ResearchRunLimits(max_execution_seconds=240)
    run_metrics = metrics or RunMetrics()
    provider = WikipediaSearchProvider(
        settings.wikipedia_language,
        user_agent=settings.wikipedia_user_agent,
    )
    model = build_chat_model(settings)
    tool = WikipediaToolFactory(provider, run_limits, run_metrics).build()
    agent = ResearchAgent(model, [tool])
    result = await ResearchOrchestrator(agent, run_limits).run(request, metrics=run_metrics)
    return result.report, result.metrics
