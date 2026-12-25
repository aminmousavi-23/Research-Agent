# Feature: Replaceable LangChain Chat Providers

## Purpose and problem

Support a local model and an OpenAI-compatible model without provider-specific message conversion in application logic.

## Responsibilities

`config.py` validates provider settings and secret handling. `infrastructure/llm.py` constructs `ChatOllama` or `ChatOpenAI`. The application accepts the common `BaseChatModel` boundary.

## Workflow and interactions

The CLI loads immutable settings and passes them to `build_chat_model`. The resulting LangChain model is injected into `ResearchAgent`, which uses its tool-binding and async invocation methods.

## LangChain components

Uses `langchain_ollama.ChatOllama` and `langchain_openai.ChatOpenAI`, with deterministic temperature. Application-level model retries are disabled; `ChatOpenAI` is configured with `max_retries=0`.

## Implementation details

Model name, endpoint, timeout, and provider are explicit. OpenAI-compatible mode requires a SecretStr API key. Endpoints require HTTPS except loopback.

## Errors and edge cases

Models must support tool calling. Local inference may take longer during model load; configure its timeout accordingly. Provider errors are not retried by this application.

## Testing

`tests/test_config.py` exercises provider selection, required credentials, and redaction without network access. Agent tests use a scripted BaseChatModel.

## Extension

Add a maintained LangChain chat integration in the factory and dependencies, then test structured tool calling and configuration before exposing it.
