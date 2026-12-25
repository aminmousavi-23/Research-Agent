# ADR-008: Return Reports Through `ToolStrategy`

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

The source expects strict JSON matching a Pydantic `ResearchReport`, corrects invalid output, and limits correction calls.

## Problem Statement

How should final output be schema-enforced across different tool-capable model providers?

## Decision

Use `ToolStrategy(ResearchReport)` with a bounded error handler and Pydantic domain validators. Bound all correction model calls by `SelfCorrectionPolicy` and `ModelCallLimitMiddleware` together.

## Alternatives Considered

- Parse raw JSON manually: rejected because LangChain structured output provides validation feedback and typed response integration.
- Provider-native JSON mode only: rejected because capability and schema enforcement vary across providers.

## Consequences

The agent returns a typed structured response. Invalid attempts produce validation feedback until the correction or model-call cap is reached.

## Trade-offs

Tool-based structured output consumes model turns and requires tool-calling support. Schema validity does not prove factual accuracy or citation support.

## Implementation Notes

`ResearchReport` and nested decision validators reject inconsistent status and uncertainty combinations.

## References

- https://reference.langchain.com/python/langchain/agents/structured_output/ToolStrategy
- https://reference.langchain.com/python/pydantic/base_model/BaseModel
