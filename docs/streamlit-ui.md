# Streamlit UI

The Streamlit app lives at `src/research_agent/presentation/streamlit_app.py`. It is a presentation layer over the same runtime used by the CLI:

```text
Streamlit form
  -> Settings + ResearchRequest
  -> presentation.runtime.run_research
  -> ResearchOrchestrator
  -> ResearchAgent + WikipediaToolFactory
  -> ResearchReport + RunMetrics
  -> report, sources, uncertainty, and run details
```

## Start the app

From the repository root:

```powershell
uv sync --extra ui
uv run streamlit run src/research_agent/presentation/streamlit_app.py
```

The app reads the same `.env` file as the CLI. Local Ollama remains the default provider. For an OpenAI-compatible endpoint, configure `LLM_PROVIDER`, `LLM_MODEL`, `OPENAI_BASE_URL`, and `OPENAI_API_KEY` as described in [configuration.md](configuration.md).

## UI behavior

- The main form accepts one focused research question at a time.
- The sidebar controls the Wikipedia edition, report language, model override, and run limits.
- Each report shows a concise summary, numbered findings, source links, evidence status, uncertainty decision, limitations, and execution counters.
- Recent questions are kept in the current browser session only; no persistent run store is introduced.
- Provider failures can render an explicit source-free demo preview. The preview is marked incomplete and never presents fabricated findings as research.

## Design and maintenance notes

The UI intentionally contains no provider or search implementation. Dependency composition belongs in `presentation/runtime.py`, while domain validation remains in Pydantic models. If another presentation layer is added, it should call `run_research` instead of duplicating provider, tool, or orchestration setup.
