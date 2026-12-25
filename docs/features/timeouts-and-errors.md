# Feature: Retry, Timeout, and Failure Handling

## Purpose and problem

Prevent transient search problems and slow calls from consuming unbounded time while preserving visibility into unexpected defects.

## Responsibilities

`WikipediaToolFactory` performs transient search retries and per-attempt timeout. `ResearchOrchestrator` applies the whole-run deadline. Chat providers use their configured request timeout.

## Workflow and interactions

Search attempts use bounded exponential backoff. Only `TransientSearchError`, connection failures, and timeouts retry. Expected permanent provider failures become structured tool results. The orchestration timeout cancels in-flight work and returns a safe incomplete report.

## LangChain components

LangChain propagates async tool execution and observations; the application owns retry policy around the search provider.

## Implementation details

`RetryPolicy` validates retry count, delay, multiplier, cap, and per-tool timeout. Model retries are disabled to avoid opaque retry multiplication.

## Errors and edge cases

A provider-raised `TimeoutError` before the orchestration deadline propagates. Unexpected tool exceptions are not retried. Cancellation is allowed to unwind.

## Testing

`tests/test_tools.py` checks transient retry. `tests/test_orchestrator.py` checks the overall deadline and cancellation.

## Extension

Add retry categories only when the underlying operation is safe to repeat and the outer deadline remains authoritative.
