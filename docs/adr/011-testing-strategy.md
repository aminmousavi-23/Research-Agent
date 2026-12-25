# ADR-011: Test the Real Agent Runtime with Scripted Models

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

Tests need to verify real tool calling and structured output without requiring paid APIs or model downloads.

## Problem Statement

How can the suite test framework integration and error policy deterministically?

## Decision

Use a scripted `BaseChatModel` fake with the real `create_agent`, fake search providers, and HTTPX `MockTransport`. Keep the default suite offline and use explicit tests for boundary behavior.

## Alternatives Considered

- Only mock `ResearchAgent`: rejected because it would not exercise LangChain's tool loop.
- Run every test against live providers: rejected because of cost, nondeterminism, and network dependence.

## Consequences

Integration behavior is exercised quickly and deterministically. Live service quality remains outside the offline suite.

## Trade-offs

The model fake must conform to LangChain's tool-binding protocol. Version pinning makes incompatibilities visible when upgrading.

## Implementation Notes

Tests are under `tests/`, using `pytest-asyncio` and `ScriptedChatModel`.

## References

- https://docs.langchain.com/oss/python/langchain/agents
- https://www.pytest.org/
