# ADR-003: Use `create_agent` with Run-Limit Middleware

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

The workflow needs model/tool rounds and a model-call ceiling. LangChain's current agent factory supplies the ReAct execution loop and supports middleware.

## Problem Statement

How should model decisions call tools while preserving a hard iteration bound?

## Decision

Build the agent with `create_agent` and `ModelCallLimitMiddleware`. Add a small application middleware that counts model turns and suppresses user-tool execution on the last permitted turn, since the model-call limiter alone can leave a final tool call without a later observation turn. Keep uncertainty-driven additional research in the application service, allocating only the remaining model-call budget to each invocation.

## Alternatives Considered

- Handwritten `bind_tools` loop: rejected because it recreates framework orchestration.
- Custom LangGraph graph: rejected because no durable branching, parallel state, or resumability requirement exists.

## Consequences

LangChain runs tool calls and feeds observations back to the model. Application code still owns policies that span several agent invocations.

## Trade-offs

Middleware behavior and state shape are framework-version-sensitive; pinned versions and end-to-end fake-model tests provide an upgrade check.

## Implementation Notes

`application/agent.py` creates the agent per bounded research cycle. `ModelCallLimitMiddleware` uses `exit_behavior="end"`; the companion budget middleware ensures the last model turn does not dispatch external tools. Missing structured output becomes an incomplete report.

## References

- https://reference.langchain.com/python/langchain/agents/create_agent
- https://reference.langchain.com/python/langchain/agents/middleware/ModelCallLimitMiddleware
