import asyncio
from dataclasses import dataclass

from research_agent.domain.models import ResearchReport, ResearchRequest
from research_agent.domain.policies import ResearchRunLimits

from .agent import ResearchAgent
from .tools import RunMetrics


@dataclass
class ResearchRunResult:
    report: ResearchReport
    metrics: RunMetrics


class ResearchOrchestrator:
    def __init__(self, agent: ResearchAgent, limits: ResearchRunLimits) -> None:
        self.agent = agent
        self.limits = limits

    async def run(
        self, request: ResearchRequest, *, metrics: RunMetrics | None = None
    ) -> ResearchRunResult:
        metrics = metrics or RunMetrics()
        timeout_scope = asyncio.timeout(self.limits.max_execution_seconds)
        try:
            async with timeout_scope:
                report = await self.agent.run(request, self.limits, metrics)
        except TimeoutError:
            if not timeout_scope.expired():
                raise
            metrics.stop_reason = "timeout"
            report = ResearchAgent.incomplete(
                f"The maximum execution time of "
                f"{self.limits.max_execution_seconds:g} seconds was exceeded."
            )
        return ResearchRunResult(report=report, metrics=metrics)
