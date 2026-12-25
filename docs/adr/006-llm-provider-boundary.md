# ADR-006: Use Official LangChain Provider Integrations

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

The reference supports Ollama-native chat and OpenAI-compatible Chat Completions, including tool calls and safe settings.

## Problem Statement

How should provider switching happen without custom request/response conversion code?

## Decision

Construct `ChatOllama` or `ChatOpenAI` behind `build_chat_model`. The application accepts `BaseChatModel`; each integration handles its provider protocol. Disable model-call retries where the integration exposes that setting, so retry behavior is explicit and not silently multiplied.

## Alternatives Considered

- Keep hand-written HTTP adapters: rejected because maintained LangChain integrations already map messages and tools.
- Add provider-specific conditionals to the application agent: rejected because model selection belongs to composition.

## Consequences

Provider selection changes settings and factory construction rather than report policy. Model availability and tool calling depend on the configured provider/model.

## Trade-offs

Provider packages add transitive dependencies and may expose provider-specific options. The factory limits provider details to one module.

## Implementation Notes

OpenAI-compatible endpoints are restricted to HTTPS or loopback HTTP. API keys use `SecretStr` and `ChatOpenAI` receives them only at construction.

## References

- https://reference.langchain.com/python/langchain_ollama/chat_models/ChatOllama
- https://reference.langchain.com/python/langchain_openai/chat_models/base/ChatOpenAI
