# ADR-002: Select LangChain as the Agent Framework

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

The reference implements provider-neutral messages and a ReAct loop manually. The requested replacement must genuinely use a maintained agent framework and support Ollama and OpenAI-compatible providers.

## Problem Statement

Which framework provides current chat model, tool, structured output, and async agent APIs without recreating the existing loop?

## Decision

Use LangChain Python 1.7.1, `langchain-openai` 1.8.11, and `langchain-ollama` 1.2.0. Use `create_agent`, `StructuredTool`, `ToolStrategy`, and official chat-model integrations.

## Alternatives Considered

- Retain custom provider adapters and manual loop: rejected because it would not meet the framework objective.
- LangGraph-authored application flow: rejected because a custom graph is unnecessary for one bounded agent and application policy loop.

## Consequences

The framework handles tool-call message sequencing and provider message mapping. The LangChain package brings LangGraph runtime dependencies transitively; the application does not import or define a custom graph.

## Trade-offs

Framework upgrades can alter agent behavior, so versions are pinned and behavior is tested using the real `create_agent` runtime with a scripted model.

## Implementation Notes

Version-pinned dependencies are in `pyproject.toml`. Structured output is explicit via `ToolStrategy` for cross-provider compatibility.

## References

- https://docs.langchain.com/oss/python/langchain/agents
- https://reference.langchain.com/python/langchain/agents/create_agent
- https://reference.langchain.com/python/langchain/agents/structured_output/ToolStrategy
