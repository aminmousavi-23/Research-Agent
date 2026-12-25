# ADR-013: Use Safe Python Logging and Explicit Run Metrics

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

The source tracks run counters and prints one JSON report. A production portfolio implementation needs diagnosable failures without recording secrets or arbitrary provider content.

## Problem Statement

What should the application expose for troubleshooting while keeping reports and secrets under caller control?

## Decision

Track per-run counters in `RunMetrics`; include them in CLI output only when `--include-metrics` is selected. Use standard Python logging for safe failure classes and diagnostics, without prompt, key, header, or raw response logging.

## Alternatives Considered

- Always print verbose traces: rejected because it changes normal JSON output and may expose user content.
- Add a tracing service as a required dependency: rejected because the project must work offline and without external observability accounts.

## Consequences

Callers can inspect counters programmatically and CLI users can opt into them. Optional tracing can be added later.

## Trade-offs

There is no persistent metrics backend or trace UI in this version.

## Implementation Notes

Counters include model iterations, search calls, accepted sources, tool attempts/retries, correction attempts, retrieval rounds, and stop reason.

## References

- https://docs.python.org/3/library/logging.html
