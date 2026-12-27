from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator


class DomainModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ResearchStatus(StrEnum):
    COMPLETED = "completed"
    INCOMPLETE = "incomplete"


class EvidenceStatus(StrEnum):
    SUFFICIENT = "sufficient"
    INSUFFICIENT = "insufficient"
    CONFLICTING = "conflicting"
    AMBIGUOUS = "ambiguous"
    MISSING = "missing"


class UncertaintyDecision(StrEnum):
    ANSWER = "answer"
    RETRIEVE_MORE = "retrieve_more"
    QUALIFY = "qualify"
    ASK_USER = "ask_user"
    ABSTAIN = "abstain"


class ResearchRequest(DomainModel):
    question: str = Field(min_length=5)
    preferred_language: str = "English"


class EvidenceAssessment(DomainModel):
    status: EvidenceStatus
    decision: UncertaintyDecision
    rationale: str = Field(min_length=1, max_length=1000)
    missing_information: list[Annotated[str, Field(min_length=1, max_length=300)]] = Field(
        default_factory=list, max_length=10
    )
    suggested_queries: list[Annotated[str, Field(min_length=3, max_length=300)]] = Field(
        default_factory=list, max_length=10
    )
    clarification_question: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def decision_has_required_context(self) -> EvidenceAssessment:
        if self.decision == UncertaintyDecision.ANSWER and self.status != EvidenceStatus.SUFFICIENT:
            raise ValueError("ANSWER requires SUFFICIENT evidence status.")
        if self.decision == UncertaintyDecision.RETRIEVE_MORE and not self.suggested_queries:
            raise ValueError("RETRIEVE_MORE requires at least one suggested query.")
        if self.decision == UncertaintyDecision.ASK_USER and not self.clarification_question:
            raise ValueError("ASK_USER requires a clarification question.")
        return self


class SearchResult(DomainModel):
    source_id: str
    title: str
    url: HttpUrl
    snippet: str | None = None


class SearchResponse(DomainModel):
    query: str
    results: list[SearchResult]
    limit_reached: bool = False


class Citation(DomainModel):
    source_id: str


class ResearchFinding(DomainModel):
    statement: str
    citations: list[Citation]


class SourceReference(DomainModel):
    source_id: str
    title: str
    url: HttpUrl


class ResearchReport(DomainModel):
    status: ResearchStatus
    summary: str
    findings: list[ResearchFinding]
    sources: list[SourceReference]
    limitations: list[str] = Field(default_factory=list)
    uncertainty: EvidenceAssessment

    @model_validator(mode="after")
    def status_matches_decision(self) -> ResearchReport:
        if (
            self.uncertainty.decision == UncertaintyDecision.ANSWER
            and self.status != ResearchStatus.COMPLETED
        ):
            raise ValueError("ANSWER requires a completed report.")
        if (
            self.uncertainty.decision in {UncertaintyDecision.ASK_USER, UncertaintyDecision.ABSTAIN}
            and self.status != ResearchStatus.INCOMPLETE
        ):
            raise ValueError("ASK_USER and ABSTAIN require an incomplete report.")
        return self
