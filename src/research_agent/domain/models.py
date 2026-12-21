from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, HttpUrl


class DomainModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ResearchStatus(StrEnum):
    COMPLETED = "completed"
    INCOMPLETE = "incomplete"


class ResearchRequest(DomainModel):
    question: str = Field(min_length=5)
    preferred_language: str = "English"


class SearchResult(DomainModel):
    source_id: str
    title: str
    url: HttpUrl
    snippet: str | None = None


class SearchResponse(DomainModel):
    query: str
    results: list[SearchResult]
    limit_reached: bool = False


class SourceDocument(DomainModel):
    source_id: str
    title: str
    url: HttpUrl
    content: str
    fetched_at: datetime


class ResearchEvidence(DomainModel):
    claim: str
    source_id: str
    supporting_quote: str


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
