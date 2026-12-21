from pydantic import ValidationError

from research_agent.application.policies import ResearchRunLimits
from research_agent.domain.models import (
    EvidenceAssessment,
    EvidenceStatus,
    ResearchRequest,
    UncertaintyDecision,
)


# region Validations

limits = ResearchRunLimits()
assert limits.max_iterations == 5

try:
    ResearchRunLimits(max_iterations=0)
except ValidationError:
    print("Zero iteration limit rejected.")

try:
    ResearchRunLimits(max_iterations=-1)
except ValidationError:
    print("Negative iteration limit rejected.")

try:
    ResearchRequest(
        question="What is RAG?",
    )
except ValidationError:
    print("Unexpected field rejected.")

# endregion

# region Uncertainty Contract Validations

valid_assessment = EvidenceAssessment(
    status=EvidenceStatus.SUFFICIENT,
    decision=UncertaintyDecision.ANSWER,
    rationale="The evidence supports the requested answer.",
)
assert valid_assessment.decision == UncertaintyDecision.ANSWER

try:
    EvidenceAssessment(
        status=EvidenceStatus.INSUFFICIENT,
        decision=UncertaintyDecision.ANSWER,
        rationale="The evidence is insufficient.",
    )
except ValidationError:
    print("ANSWER with insufficient evidence rejected.")

try:
    EvidenceAssessment(
        status=EvidenceStatus.INSUFFICIENT,
        decision=UncertaintyDecision.RETRIEVE_MORE,
        rationale="More information is needed.",
    )
except ValidationError:
    print("RETRIEVE_MORE without suggested queries rejected.")

try:
    EvidenceAssessment(
        status=EvidenceStatus.AMBIGUOUS,
        decision=UncertaintyDecision.ASK_USER,
        rationale="The request is ambiguous.",
    )
except ValidationError:
    print("ASK_USER without clarification question rejected.")

# endregion

try:
    from research_agent.domain.models import ResearchReport, ResearchStatus
    ResearchReport(
        status=ResearchStatus.INCOMPLETE,
        summary="Incomplete answer.",
        findings=[],
        sources=[],
        uncertainty=EvidenceAssessment(
            status=EvidenceStatus.SUFFICIENT,
            decision=UncertaintyDecision.ANSWER,
            rationale="Sufficient evidence.",
        ),
    )
except ValidationError:
    print("ANSWER with incomplete report status rejected.")
