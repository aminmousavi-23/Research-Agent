# ADR-005: Register Typed Tools Through LangChain

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

The reference tool dispatcher validates Pydantic arguments, rejects duplicate names, and returns structured errors. LangChain tools expose schemas to models and own invocation.

## Problem Statement

How can tools remain extensible while preserving argument validation and search-specific budgets?

## Decision

Accept a list of LangChain `BaseTool` objects in `ResearchAgent`, validate unique names, and create Wikipedia search as a `StructuredTool` backed by `SearchArguments`. Keep search budget, retries, and result deduplication in an application wrapper.

## Alternatives Considered

- Register only provider-native tool JSON: rejected because LangChain tool schemas and execution already supply this boundary.
- Put all run policy inside the Wikipedia adapter: rejected because provider infrastructure should not own application budgets.

## Consequences

New general tools can be added at composition time. Search tools requiring the research budget use an explicit wrapper.

## Trade-offs

LangChain tools are framework objects at the application boundary; their I/O dependencies remain constructor-injected.

## Implementation Notes

Expected provider failures are serialized into tool observations; unexpected errors propagate.

## References

- https://reference.langchain.com/python/langchain_core/tools/StructuredTool
- https://reference.langchain.com/python/langchain_core/tools/BaseTool
