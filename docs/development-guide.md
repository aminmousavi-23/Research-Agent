# Development Guide

## Understand the code

Start with `domain/models.py` and `domain/policies.py` for contracts and invariants. Read `application/agent.py` for the LangChain ReAct setup and uncertainty decisions, then `application/tools.py` for search budgets and retry behavior. `orchestrator.py` enforces the overall deadline. Follow provider details in `infrastructure/llm.py` and `infrastructure/wikipedia.py`; `presentation/runtime.py` composes them for both `presentation/cli.py` and `presentation/streamlit_app.py`.

## Set up

Use Python 3.14.6 exactly. The `.python-version` file pins uv to that interpreter. Run `uv sync --extra dev --extra ui` to install the development environment, or use `python -m pip install -e ".[dev,ui]"`. The UI extra is included in that command. Configuration is optional for tests. For an actual run, configure local Ollama or an OpenAI-compatible model in `.env`.

## Make a change

Keep domain types independent of transport and LangChain provider classes. Add application policy only when it spans tool or run lifecycle. Implement I/O in infrastructure behind an async protocol. Inject models, tools, and providers rather than constructing them in domain code. Keep provider composition in `presentation/runtime.py`, and keep Streamlit focused on state and rendering. Define tool arguments with Pydantic and give tools unique stable names. Extend the deterministic tests around the changed boundary and update feature, architecture, config, and README docs when behavior changes.

## Code quality

Run `ruff format src tests`, `ruff check src tests`, `mypy src`, and `python -m pytest -q`. Don't log API keys, request headers, private prompt content, or raw third-party error bodies. Avoid adding runtime dependencies when existing standard-library or LangChain components cover the behavior.

## Release check

Check `git status` and the diff before packaging. Ensure `.env`, `.venv`, caches, build output, and logs are excluded. The final release archive is generated from the project tree and should contain no local configuration or runtime artifacts.
