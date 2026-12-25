import asyncio

import pytest

from research_agent.application.orchestrator import ResearchOrchestrator
from research_agent.domain.models import ResearchRequest
from research_agent.domain.policies import ResearchRunLimits


class SlowAgent:
    def __init__(self) -> None:
        self.cancelled = False

    async def run(self, request, limits, metrics):
        try:
            await asyncio.sleep(1)
        finally:
            self.cancelled = True


@pytest.mark.asyncio
async def test_overall_deadline_returns_incomplete_report_and_cancels_run() -> None:
    agent = SlowAgent()
    result = await ResearchOrchestrator(agent, ResearchRunLimits(max_execution_seconds=0.01)).run(
        ResearchRequest(question="What does a research agent do?")
    )
    assert result.report.status.value == "incomplete"
    assert result.metrics.stop_reason == "timeout"
    assert result.report.uncertainty.decision.value == "abstain"
    assert agent.cancelled is True
