from typing import Required, TypedDict

from .policies import AgentStopReason
from ..domain.models import (
    ResearchEvidence,
    ResearchReport,
    ResearchRequest,
    ResearchStatus,
    SearchResult,
    SourceDocument,
)


class ResearchState(TypedDict, total=False):
    request: Required[ResearchRequest]
    search_queries: list[str]
    search_results: list[SearchResult]
    documents: list[SourceDocument]
    evidence: list[ResearchEvidence]
    iteration_count: int
    search_call_count: int
    tool_attempt_count: int
    tool_retry_count: int
    correction_attempt_count: int
    correction_succeeded: bool
    source_count: int
    stop_reason: AgentStopReason | None
    status: ResearchStatus
    final_report: ResearchReport | None
