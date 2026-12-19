from typing import Required, TypedDict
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
    status: ResearchStatus
    final_report: ResearchReport | None
