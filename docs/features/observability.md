# Feature: Run Metrics and Safe Diagnostics

## Purpose and problem

Expose enough run context to understand limits and outcomes without including secrets or changing default JSON report output.

## Responsibilities

`RunMetrics` collects model iterations, search calls, unique sources, tool attempts, retries, correction attempts, retrieval rounds, and stop reason. The CLI optionally serializes metrics and uses Python logging for safe failure diagnostics.

## Workflow and interactions

One metrics object is created per run and shared with its bounded tool and agent. `--include-metrics` adds a JSON `execution` object; normal invocation prints only the report.

## LangChain components

The agent is observable through its returned message state for model-turn counting. No external tracing callback is installed by default.

## Implementation details

Metrics are in-memory and request-scoped. Provider responses, credentials, prompt contents, and authorization headers are not logged.

## Errors and edge cases

An unexpected model failure may terminate before a report or final metrics are printed. Metrics are not persisted across processes.

## Testing

Agent and tool tests assert counters; configuration tests ensure API keys are redacted.

## Extension

An opt-in LangSmith or OpenTelemetry callback can be added after documenting data handling and making trace collection explicit.
