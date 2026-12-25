# ADR-009: Distinguish Expected Tool Failures from Programming Errors

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

The source returns structured observations for invalid tool input and expected search failure, retries only transient failures, and lets unexpected exceptions surface.

## Problem Statement

How can the agent recover from expected search issues without hiding defects or retrying permanent failures?

## Decision

Return structured JSON observations for provider and input failures; retry only `TransientSearchError`, connection failure, and timeout with bounded exponential backoff. Propagate unexpected tool exceptions. The CLI emits a safe exception class diagnostic.

## Alternatives Considered

- Retry all exceptions: rejected because permanent errors and bugs would be repeated.
- Log and suppress all exceptions: rejected because it hides programming defects.

## Consequences

The model can react to expected tool failures; unexpected defects are observable to callers and tests.

## Trade-offs

Provider error categories must remain accurate. Error text sent to a model is limited to safe messages and does not include response bodies.

## Implementation Notes

Retries use one policy with finite tool timeout, retry count, initial delay, multiplier, and delay cap.

## References

- https://docs.python.org/3/library/asyncio-task.html#timeouts
