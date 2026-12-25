# ADR-004: Use LangChain's ReAct Tool Cycle

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

The source agent follows the ReAct pattern: model action, tool execution, observation, then another model turn.

## Problem Statement

How can tool interaction remain native to LangChain instead of being manually encoded as provider-specific messages?

## Decision

Register LangChain tools in `create_agent` and let its runtime perform tool-call and observation turns. The application adds only the run-wide policy cycle for uncertainty-directed retrieval.

## Alternatives Considered

- Text-parsed `Thought/Action/Observation` output: rejected because provider tool calling is structured and avoids fragile text parsing.
- Directly implement another ReAct loop: rejected because `create_agent` already owns this behavior.

## Consequences

Provider chat models use their native tool-calling support through the LangChain integrations. Scripted tests exercise actual tool execution and observation return.

## Trade-offs

Tool-capable model behavior varies; configuration requires a tool-capable model and the system prompt does not treat snippets as instructions.

## Implementation Notes

The registered Wikipedia tool is a `StructuredTool` with a Pydantic argument schema.

## References

- https://docs.langchain.com/oss/python/langchain/agents
- https://reference.langchain.com/python/langchain_core/tools/StructuredTool
