# Feature: Uncertainty and Bounded Retrieval

## Purpose and problem

Make evidence gaps visible and avoid presenting every model response as equally supported.

## Responsibilities

`EvidenceAssessment` validates status and decision context. `ResearchAgent` applies `answer`, `retrieve_more`, `qualify`, `ask_user`, and `abstain` choices and enforces retrieval-round, search, source, and iteration bounds.

## Workflow and interactions

The model returns a structured assessment in the report. `answer` returns a sufficient report; `retrieve_more` may start another agent cycle with suggested queries; `qualify` adds rationale to limitations; `ask_user` returns incomplete with a clarification prompt; `abstain` removes findings. Exhausted retrieval qualifies only if cited findings exist, otherwise it abstains.

## LangChain components

The assessment is returned through LangChain `ToolStrategy(ResearchReport)`; the control policy remains in the application.

## Implementation details

Suggested query count is capped, and all execution budgets stay hard limits. The state counters are scoped to one run.

## Errors and edge cases

An invalid decision/schema is corrected only within correction and model-call budgets. No search tool means retrieval is unavailable. Model-reported sufficiency is not independent verification.

## Testing

`tests/test_domain.py` checks decision contracts. `tests/test_agent.py` checks abstention and unavailable retrieval; tool tests cover budgets.

## Extension

Add evidence quality signals as separately validated domain fields and keep any automated source verification distinct from model-reported assessment.
