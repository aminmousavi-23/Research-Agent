import pytest
from pydantic import ValidationError

from research_agent.domain.models import (
    EvidenceAssessment,
    EvidenceStatus,
    ResearchReport,
    ResearchStatus,
    UncertaintyDecision,
)
from research_agent.domain.policies import ResearchRunLimits


def test_answer_requires_sufficient_evidence() -> None:
    with pytest.raises(ValidationError):
        EvidenceAssessment(status="missing", decision="answer", rationale="Not enough.")


def test_retrieve_more_requires_query() -> None:
    with pytest.raises(ValidationError):
        EvidenceAssessment(status="insufficient", decision="retrieve_more", rationale="Need more.")


def test_ask_user_requires_question() -> None:
    with pytest.raises(ValidationError):
        EvidenceAssessment(status="ambiguous", decision="ask_user", rationale="Ambiguous.")


def test_report_rejects_answer_with_incomplete_status() -> None:
    with pytest.raises(ValidationError):
        ResearchReport(
            status=ResearchStatus.INCOMPLETE,
            summary="x",
            findings=[],
            sources=[],
            uncertainty=EvidenceAssessment(
                status=EvidenceStatus.SUFFICIENT,
                decision=UncertaintyDecision.ANSWER,
                rationale="Enough.",
            ),
        )


def test_limits_reject_zero() -> None:
    with pytest.raises(ValidationError):
        ResearchRunLimits(max_iterations=0)


def test_limits_reject_infinite_deadline() -> None:
    with pytest.raises(ValidationError):
        ResearchRunLimits(max_execution_seconds=float("inf"))
