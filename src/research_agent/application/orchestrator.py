import asyncio
from typing import Protocol

from ..domain.models import (
    EvidenceAssessment,
    EvidenceStatus,
    ResearchReport,
    ResearchRequest,
    ResearchStatus,
    UncertaintyDecision,
)
from .policies import ResearchRunLimits
from .state import ResearchState


# region Agent Contract

class ResearchAgentRunner(Protocol):
    async def run(
            self,
            state: ResearchState,
            *,
            limits: ResearchRunLimits,
    ) -> ResearchState:
        ...


# endregion


# region Research Orchestrator

class ResearchOrchestrator:
    def __init__(
            self,
            agent: ResearchAgentRunner,
            limits: ResearchRunLimits,
    ) -> None:
        self._agent = agent
        self._limits = limits

    async def run(self, request: ResearchRequest) -> ResearchReport:
        initial_state = self._create_initial_state(request)
        timeout_scope = asyncio.timeout(self._limits.max_execution_seconds)

        try:
            async with timeout_scope:
                final_state = await self._agent.run(
                    initial_state,
                    limits=self._limits,
                )
        except TimeoutError:
            # Preserve provider-level TimeoutError; only handle this scope's timeout.
            if not timeout_scope.expired():
                raise
            return self._create_timeout_report()

        return self._extract_report(final_state)

    # region State Initialization

    def _create_initial_state(self, request: ResearchRequest) -> ResearchState:
        return ResearchState(
            request=request,
            search_queries=[],
            search_results=[],
            documents=[],
            evidence=[],
            iteration_count=0,
            search_call_count=0,
            source_count=0,
            stop_reason=None,
        )

    # endregion

    # region Timeout Handling

    def _create_timeout_report(self) -> ResearchReport:
        return ResearchReport(
            status=ResearchStatus.INCOMPLETE,
            summary="Research could not be completed within the time limit.",
            findings=[],
            sources=[],
            limitations=[
                "The maximum execution time of "
                f"{self._limits.max_execution_seconds} seconds was exceeded."
            ],
            uncertainty=EvidenceAssessment(
                status=EvidenceStatus.MISSING,
                decision=UncertaintyDecision.ABSTAIN,
                rationale="The research run timed out before evidence could be assessed.",
            ),
        )

    # endregion

    # region Result Validation

    def _extract_report(self, state: ResearchState) -> ResearchReport:
        report = state.get("final_report")
        if report is None:
            raise RuntimeError(
                "Agent completed without producing a final report."
            )
        if not isinstance(report, ResearchReport):
            raise TypeError("Agent returned an invalid final_report type.")
        return report

    # endregion

# endregion
