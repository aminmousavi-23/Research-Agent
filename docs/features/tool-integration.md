# Feature: Tool Integration and Search Budgets

## Purpose and problem

Expose typed, asynchronous research operations to a model while retaining controlled execution and stable observations.

## Responsibilities

`application/tools.py` validates unique registered names, creates the `search` `StructuredTool`, validates `SearchArguments`, enforces search/source budgets, deduplicates results, retries transient failures, and records counters.

## Workflow and interactions

LangChain invokes the tool with JSON arguments. Pydantic validates them before `SearchProvider.search`. The wrapper checks call and source capacity, performs a bounded retry if needed, accepts only new source IDs, and returns a JSON `SearchResponse` observation.

## LangChain components

Uses `BaseTool` and `StructuredTool.from_function` with a Pydantic `args_schema` and async coroutine.

## Implementation details

Invalid arguments are rejected by the LangChain tool schema. Search call count includes provider attempts. Accepted source count includes unique IDs only. A truncated or capped result response reports `limit_reached`.

## Errors and edge cases

Search-limit exhaustion returns structured error JSON. Expected provider failures return a safe observation. Transient failures/timeouts retry; unexpected programming errors propagate. Duplicate results do not consume capacity.

## Testing

`tests/test_tools.py` verifies retries, counters, duplicate handling, truncation, and call limits.

## Extension

Add non-search tools as LangChain tools and register at the composition root. For another search source, implement `SearchProvider` and reuse or extend the bounded wrapper.
