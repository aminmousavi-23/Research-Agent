<div align="center">

# Research Agent LangChain

**Ask a question. Get a grounded answer with its sources.**

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-local-7c3aed?logo=ollama&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.7-0F766E?logo=langchain&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69-FF4B4B?logo=streamlit&logoColor=white)

<img src="docs/images/streamlit-preview.PNG" alt="Research Agent showing an answer with its sources" width="900">

</div>
A bounded, uncertainty-aware research agent built with LangChain's Python agent and tool abstractions. It uses a configured chat model, searches a selected Wikipedia edition, and returns a validated JSON research report with findings, source references, limitations, and an explicit uncertainty assessment.

# Research Agent LangChain

A bounded, uncertainty-aware research agent built with LangChain's Python agent and tool abstractions. It uses a configured chat model, searches a selected Wikipedia edition, and returns a validated JSON research report with findings, source references, limitations, and an explicit uncertainty assessment.

## Objectives and features

This independent project preserves the reference application's user-facing research workflow while adopting LangChain for model integration and ReAct tool orchestration. Features include:

- LangChain `create_agent` ReAct loop with async tool execution.
- LangChain `ChatOllama` for local Ollama and `ChatOpenAI` for OpenAI-compatible Chat Completions endpoints.
- Pydantic structured report output with bounded formatting correction.
- Wikipedia MediaWiki article search for any supported language edition; results include stable page IDs, links, and cleaned snippets.
- Per-run model-call, search-call, unique-source, and whole-execution limits.
- Deduplicated source acceptance, retry/backoff for transient search errors, and cancellation on timeout.
- Explicit uncertainty choices: answer, retrieve more, qualify, ask the user, or abstain.
- Safe configuration loading and secret-aware settings.
- Deterministic offline tests; no API key or live model is needed by the default suite.

The search tool searches article titles and excerpts; the application does not fetch full article pages or independently verify claims against article contents.

## Technology

Python 3.14.6, LangChain 1.7.1, `langchain-openai` 1.8.11, `langchain-ollama` 1.2.0, Streamlit 1.69.0, Pydantic 2.14.4, HTTPX 0.29.0, and python-dotenv 1.2.4. The `langchain` package depends transitively on LangGraph for its current agent runtime; this project uses LangChain's supported `create_agent` API and does not define a custom LangGraph graph.

## Architecture

```mermaid
flowchart LR
  UI[Presentation / CLI + Streamlit] --> Settings[Settings]
  UI --> Runtime[Shared presentation runtime]
  Runtime --> Orchestrator[Run orchestrator]
  Orchestrator --> App[Research agent]
  App --> LC[LangChain create_agent + ToolStrategy]
  LC --> Models[ChatOllama / ChatOpenAI]
  LC --> Tools[Structured Wikipedia tool]
  Tools --> Wiki[MediaWiki API adapter]
  App --> Domain[Pydantic reports and policies]
```

The domain owns request/report types and validation. Application services own run-wide policy. Infrastructure adapts chat providers and Wikipedia. The shared presentation runtime constructs dependencies for both interfaces. See [architecture.md](docs/architecture.md), [architecture-overview.md](docs/architecture-overview.md), and the [project structure](docs/project-structure.md).

## Project structure

```text
src/research_agent/
  application/       Agent, bounded search tool and run orchestration
  domain/            Research models, provider contracts and policies
  infrastructure/    LangChain chat models and Wikipedia adapter
  presentation/      CLI and Streamlit composition
tests/               Offline deterministic tests
docs/                Architecture, feature, development and testing guides
docs/adr/             Architecture Decision Records
```

## Requirements and installation

Use Python 3.14.6 exactly. The `.python-version` file pins uv to that interpreter. The project commits `uv.lock` for transitive dependency reproducibility. With uv installed, sync the exact locked environment:

```powershell
uv sync --extra dev --extra ui
```

Alternatively, install the exact direct versions declared by `pyproject.toml` with pip:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,ui]"
```

Direct project dependencies are pinned in `pyproject.toml`; `uv.lock` pins the complete resolution. Local mode also requires an Ollama server and a tool-capable model such as `llama3.2:3b`. OpenAI-compatible mode needs network access and a model that supports tool calling.

## Configuration

Copy `.env.example` to `.env`, then select a provider. `.env` is ignored by Git; never place credentials in `.env.example`.

Local Ollama defaults:

```dotenv
LLM_PROVIDER=local
LLM_MODEL=llama3.2:3b
OLLAMA_HOST=http://127.0.0.1:11434
LLM_TIMEOUT_SECONDS=120
WIKIPEDIA_LANGUAGE=en
```

OpenAI-compatible endpoint:

```dotenv
LLM_PROVIDER=openai_compatible
LLM_MODEL=gpt-6-luna
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=provided-privately
```

`OPENAI_BASE_URL` must use HTTPS except for loopback development endpoints and must not contain credentials, a query, or a fragment. The full environment-variable reference and precedence are in [configuration.md](docs/configuration.md).

## Run the agent

Start Ollama and make the model available:

```powershell
ollama serve
ollama pull llama3.2:3b
```

From the project root:

```powershell
python -m research_agent.main "How do rain gardens reduce runoff?"
```

The CLI prints a JSON `ResearchReport`. Override model or edition for one run:

```powershell
python -m research_agent.main --model llama3.2:3b --wiki-language fa --report-language Persian "How do rain gardens reduce runoff?"
```

Use `--env-file PATH` for another dotenv file, `--ollama-host URL` for local mode, and `--include-metrics` to include execution counters and the stop reason in the JSON output. CLI settings override process environment, which overrides the dotenv file, which overrides defaults.

## Run the Streamlit workspace

The project also includes a polished Streamlit presentation for interactive research. It uses the same presentation runtime as the CLI, so provider setup, search budgets, structured output, uncertainty handling, and source acceptance stay consistent across both interfaces.

Install the UI extra and start the app from the project root:

```powershell
uv sync --extra ui
uv run streamlit run src/research_agent/presentation/streamlit_app.py
```

The workspace lets you choose the Wikipedia edition, report language, model override, and per-run limits. A run displays the answer, numbered findings, source links, evidence assessment, limitations, search queries, and execution counters. If the provider is unavailable, the default demo fallback shows an explicit incomplete preview without inventing research findings; turn it off in the sidebar when provider failures should be surfaced directly.

## Agent and ReAct lifecycle

The application builds a LangChain `create_agent` with the selected chat model, a registered `StructuredTool`, `ToolStrategy(ResearchReport)`, and `ModelCallLimitMiddleware`. LangChain handles assistant tool-call messages, invokes tools, returns observations, and continues until it produces the structured response or reaches its model-call bound. The application then applies uncertainty policy. A `retrieve_more` response may start another bounded agent cycle with collected search results and suggested queries, subject to the run-wide remaining iteration, search, source, and retrieval-round limits. An outer `asyncio.timeout` covers the complete run.

Tool arguments use Pydantic validation. Expected validation and provider failures return structured observations; only transient search failures and timeouts are retried. Unexpected failures propagate. Final reports are validated against the Pydantic schema; LangChain's `ToolStrategy` sends bounded validation feedback, limited by both its correction policy and the model-call limit.

## Add a tool

Create a LangChain `BaseTool` or `StructuredTool` with an explicit Pydantic `args_schema` and an async `coroutine` where I/O is involved. Give it a stable unique name and a clear description. Register it by passing it into `ResearchAgent(model, tools=[...])` in the composition root. Keep external I/O in infrastructure and pass dependencies through the tool's constructor. Add tests for valid arguments, invalid arguments, expected errors, cancellation, and interactions with budgets. Search tools that should participate in retrieval-budget logic should use a corresponding application wrapper modeled on `WikipediaToolFactory`.

## Tests and quality checks

```powershell
python -m pytest -q
ruff check src tests
ruff format --check src tests
mypy src
```

All default tests use scripted LangChain model responses, fake providers, and HTTPX `MockTransport`. They need no paid endpoint, Ollama service, or live Wikipedia access. The separate testing guide describes adding any future opt-in network checks.

## Error handling and troubleshooting

An incomplete report can indicate a model-call limit, invalid structured output, timeout, exhausted retrieval budget, abstention, or a clarification request. Use `--include-metrics` to inspect counters and the stop reason. Check that the configured model supports tool calling and, for local mode, that Ollama is running with the selected model pulled. A Wikipedia HTTP failure is returned to the agent as a safe tool observation; transient failures receive bounded retries. The CLI does not print provider response bodies or credentials.

## Documentation and decisions

- [Project overview (PDF)](docs/project-overview/research_agent_project_overview.pdf)
- [Feature inventory](docs/feature-inventory.md)
- [Source project analysis](docs/project-analysis.md)
- [Architecture](docs/architecture.md)
- [Development guide](docs/development-guide.md)
- [Testing guide](docs/testing-guide.md)
- [Configuration reference](docs/configuration.md)
- [Streamlit UI guide](docs/streamlit-ui.md)
- [Roadmap](docs/roadmap.md)
- [Architecture Decision Records](docs/adr/)

## Known limitations and future work

Wikipedia search provides snippets and links, but full-page reading and quote extraction are not implemented. The model-reported evidence assessment and schema validation do not prove factual accuracy or citation support. There is no general web search, persistent run store, model-call retry policy, or independent citation verifier. Planned follow-up items are listed in [roadmap.md](docs/roadmap.md); no future item is presented as implemented.
