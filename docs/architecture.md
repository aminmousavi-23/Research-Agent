# Architecture

## Layers

### Domain

`domain/models.py` owns the Pydantic request, evidence assessment, search result/response, citation, source reference, and report types. `domain/policies.py` owns immutable limits and stop reasons. `domain/contracts.py` describes the async search provider boundary and typed provider failures.

### Application

`application/agent.py` composes LangChain's `create_agent`, `ToolStrategy`, and `ModelCallLimitMiddleware`, then applies run-wide uncertainty and retrieval policy. `application/tools.py` creates the bounded LangChain Wikipedia `StructuredTool` and records per-run metrics. `application/orchestrator.py` places the full run inside the cancellation deadline and converts only its own timeout into an incomplete report.

### Infrastructure

`infrastructure/llm.py` constructs LangChain `ChatOllama` or `ChatOpenAI`. `infrastructure/wikipedia.py` calls the MediaWiki API with HTTPX and validates the response. These integrations do not leak transport response types into application report models.

### Presentation

`presentation/cli.py` parses arguments, loads settings, wires providers, and emits JSON. `main.py` is the module entry point. The CLI is the only composition root.

## Dependencies

```mermaid
flowchart TD
  presentation --> application
  presentation --> infrastructure
  application --> domain
  application --> langchain[LangChain agent and tools]
  infrastructure --> domain
  infrastructure --> langchain_models[LangChain model integrations]
  infrastructure --> httpx
  domain --> pydantic
```

The infrastructure depends inward on domain contracts. The presentation layer chooses concrete implementations. Provider changes are localized to settings and `build_chat_model`; adding a normal agent tool does not require changing the agent loop.

## Execution sequence

1. Parse a `ResearchRequest`, resolve environment configuration, construct one chat model and one search provider.
2. Allocate per-run `RunMetrics` and create a bounded `StructuredTool` around the search provider.
3. The orchestrator starts `ResearchAgent.run` under an overall async timeout.
4. `create_agent` runs the model/tool ReAct loop using the structured `ResearchReport` response strategy and model-call middleware. A companion middleware prevents a final-turn tool call from running without another model turn to inspect its observation.
5. Search execution checks attempt/source limits, retries only transient failures, deduplicates source IDs, and returns accepted JSON observations.
6. The application interprets report uncertainty. It returns, qualifies, asks for clarification, abstains, or starts another bounded cycle when allowed.
7. The CLI serializes the report, with optional metrics.

## State and concurrency

Mutable `RunMetrics` is allocated for one run and shared by that run's tool and application service. It must not be reused across concurrent requests. Model instances and search providers are injected at construction. Search calls and model calls are awaited. The run timeout cancels in-flight async work.

## Framework boundary and limitation

LangChain is the agent and provider framework. `create_agent` internally uses LangGraph-backed runtime machinery as part of LangChain's implementation; the project does not import LangGraph directly or author a custom graph because the lifecycle needs one bounded agent loop plus a small application policy loop. See ADR-003 and ADR-004.
