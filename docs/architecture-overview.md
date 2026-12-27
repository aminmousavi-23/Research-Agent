# Architecture Overview

## System shape

The project keeps research policy and report types in the domain/application layers. Infrastructure supplies LangChain chat models and the Wikipedia search provider. The CLI and Streamlit workspace are presentation layers; both call the shared presentation runtime, which resolves settings, constructs providers and tools, and calls the orchestrator. LangChain's `create_agent` manages the tool-calling message loop; the application retains policy that spans an entire research run, such as source budgets, uncertainty-directed follow-up, and the outer deadline.

```mermaid
flowchart TD
  UI[CLI / Streamlit presentation] --> Config[Validated configuration]
  UI --> Runtime[Shared presentation runtime]
  Runtime --> Orchestrator[Research orchestrator]
  Orchestrator --> Agent[LangChain create_agent]
  Agent --> Model[ChatOpenAI or ChatOllama]
  Agent --> Tool[Registered Wikipedia search tool]
  Tool --> Search[Wikipedia search adapter]
  Runtime --> Domain[Research models and policies]
```

## Dependency direction

The domain imports only Pydantic and Python standard-library types. The application depends on domain contracts and LangChain's stable agent/tool abstractions. Infrastructure implements the model and search boundaries. Presentation depends on the application and infrastructure composition boundaries. Infrastructure-specific details do not enter domain models.

## Run boundaries

Each research request has one validated state and one overall deadline. One `create_agent` invocation performs a bounded ReAct cycle with the registered tools and `ResearchReport` response schema. The application validates and interprets that response. A permitted `retrieve_more` decision starts another bounded cycle with collected context and suggested queries. Search tool wrappers enforce attempt and source limits and return structured observations for expected input/provider errors. Unexpected programming errors remain visible. The run ends with a typed status and stop reason.

## Decisions

The project uses LangChain's agent factory and integrations rather than hand-encoding provider protocols. It does not directly add LangGraph application graphs: the source lifecycle is a single bounded agent with a small outer policy loop, and `create_agent` is the supported LangChain abstraction for that requirement. See the ADRs for the tradeoffs and middleware choices.
