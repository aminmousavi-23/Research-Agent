# Simple Research Agent

A bounded, provider-agnostic research agent project. The current implementation focuses on the domain contracts, run limits, orchestration, and a framework-free ReAct loop.

## Requirements

- Python 3.12 or newer
- Pydantic 2.x

## Setup (Windows PowerShell)

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

If Python 3.14 is not installed, replace `3.14` with an installed Python version that is 3.12 or newer.

## Run tests

From the repository root:

```powershell
python -m unittest discover -s test -p "test_*.py" -v
```

## Current architecture

```text
src/research_agent/
  application/
    agent.py          # Framework-free bounded ReAct loop
    orchestrator.py   # Request entry point and overall execution timeout
    policies.py       # Per-run limits
    state.py          # Typed research state
  domain/
    contracts.py      # Provider interfaces (Protocols)
    llm.py            # Provider-neutral LLM message/tool models
    models.py         # Research domain models
  main.py             # Reserved for the future composition root / CLI

test/
  test_agent.py
  test_llm.py
  test_model.py
  test_orchestrator.py
```

## Not implemented yet

- Concrete LLM provider (Ollama or hosted API)
- Concrete web search provider and page reader
- Concrete tool dispatcher and tool argument validation
- Enforcement of `max_search_calls` and `max_sources`
- Evidence collection, citation integrity checks, and research reflection
- CLI composition in `main.py`
- Provider/tool failure recovery, retry and backoff

The current `ResearchAgent` is an application-level skeleton. Passing the tests does not mean that end-to-end web research is available yet.
