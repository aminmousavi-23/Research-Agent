import asyncio

from research_agent.application.orchestrator import ResearchOrchestrator
from research_agent.application.policies import ResearchRunLimits
from research_agent.application.state import ResearchState
from research_agent.domain.models import (
    EvidenceAssessment,
    EvidenceStatus,
    ResearchReport,
    ResearchRequest,
    ResearchStatus,
    UncertaintyDecision,
)


class FakeResearchAgent:
    def __init__(self, should_timeout: bool = False):
        self.should_timeout = should_timeout

    async def run(
            self,
            state: ResearchState,
            *,
            limits: ResearchRunLimits,
    ) -> ResearchState:
        if self.should_timeout:
            await asyncio.sleep(5)

        state["final_report"] = ResearchReport(
            status=ResearchStatus.COMPLETED,
            summary="Research completed successfully.",
            findings=[],
            sources=[],
            uncertainty=EvidenceAssessment(
                status=EvidenceStatus.SUFFICIENT,
                decision=UncertaintyDecision.ANSWER,
                rationale="The evidence is sufficient for this test response.",
            ),
        )

        return state


async def test_successful_research():
    agent = FakeResearchAgent()
    limits = ResearchRunLimits(max_execution_seconds=10)

    orchestrator = ResearchOrchestrator(agent, limits)

    report = await orchestrator.run(
        ResearchRequest(question="What is Agentic AI?")
    )

    assert report.status == ResearchStatus.COMPLETED
    assert report.summary == "Research completed successfully."


async def test_research_timeout():
    agent = FakeResearchAgent(should_timeout=True)
    limits = ResearchRunLimits(max_execution_seconds=1)

    orchestrator = ResearchOrchestrator(agent, limits)

    report = await orchestrator.run(
        ResearchRequest(question="What is Agentic AI?")
    )

    assert report.status == ResearchStatus.INCOMPLETE
    assert len(report.limitations) > 0


async def main():
    await test_successful_research()
    print("Successful research test: PASSED")

    await test_research_timeout()
    print("Research timeout test: PASSED")


if __name__ == "__main__":
    asyncio.run(main())
