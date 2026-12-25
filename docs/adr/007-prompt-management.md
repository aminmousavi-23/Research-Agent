# ADR-007: Keep the System Prompt Versioned in Application Code

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

The agent needs stable instructions for evidence handling, tool use, uncertainty, and report language. The source also constructs its prompt in the application.

## Problem Statement

Should prompts be fetched remotely, stored in provider configuration, or versioned with the behavior they govern?

## Decision

Keep a named system prompt constant in `application/agent.py` and format only the requested report language. User question and retrieval context remain messages, not executable tool instructions.

## Alternatives Considered

- Remote prompt registry: rejected for this standalone project because it adds service and versioning requirements.
- Provider-specific prompt settings: rejected because the same instructions apply to both providers.

## Consequences

Prompt changes are reviewed with application behavior and tested through deterministic agent runs.

## Trade-offs

Prompt changes require a package release; optional prompt registry integration can be added if operational requirements emerge.

## Implementation Notes

Tool results are explicitly described as untrusted reference material. No secrets or private prompt data are logged.

## References

- https://docs.langchain.com/oss/python/langchain/agents
