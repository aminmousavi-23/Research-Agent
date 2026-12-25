# ADR-010: Use Async Calls with a Whole-Run Deadline

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

Model and Wikipedia operations are I/O-bound and the source supports cancellation of in-flight search under an overall deadline.

## Problem Statement

How should the application use async operations while bounding slow providers and avoiding leaked tasks?

## Decision

Use LangChain `ainvoke`, async tool coroutines, HTTPX async requests, and `asyncio.timeout` for tool attempts and the complete run.

## Alternatives Considered

- Synchronous calls in the agent loop: rejected because they block the event loop and do not provide structured cancellation.
- Separate background tasks with polling: rejected because sequential ReAct depends on the immediate observation.

## Consequences

Cancellation reaches in-flight model/tool operations. The whole-run timeout returns an incomplete report only when its own deadline expires.

## Trade-offs

Cancellation support depends on provider client behavior. Per-request and whole-run deadlines are separate and must be configured coherently.

## Implementation Notes

The CLI uses `asyncio.run`; embedders can await the orchestrator directly.

## References

- https://docs.python.org/3/library/asyncio-task.html#timeouts
- https://reference.langchain.com/python/langchain/agents/create_agent
