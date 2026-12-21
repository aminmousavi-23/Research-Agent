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
    policies.py       # Per-run limits, stop reasons, and retry policy
    state.py          # Typed research state and execution counters
    tools.py          # Tool registry, categories, argument validation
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

## Current stop-condition behavior

- `max_iterations` bounds the number of LLM iterations.
- `max_search_calls` bounds dispatched search-tool attempts. Invalid search arguments
  also consume a call, preventing malformed repeated requests from bypassing the budget.
- `max_sources` bounds the number of unique `SearchResult` items accepted into state.
  Duplicate `source_id` values do not consume additional capacity.
- `max_execution_seconds` bounds the complete orchestrated run.
- `ResearchState` records iteration, search-call, unique-source, tool-attempt, and
  tool-retry counters, plus the terminal `AgentStopReason`.
- Tool execution retries only explicitly transient failures (`RetryableToolError`,
  connection failures, and timeouts). `RetryPolicy` bounds retries, exponential
  backoff, and each individual tool attempt timeout.
- Invalid tool arguments and unknown-tool results are structured responses, not
  exceptions, so they are not retried. Unexpected programming errors are allowed
  to propagate rather than being silently retried.

Tools must declare `category` as `ToolCategory.SEARCH` or `ToolCategory.OTHER`.
A search tool must return a JSON string that validates as `SearchResponse`; malformed
search output is rejected and does not add sources. `SearchResponse.limit_reached`
indicates that the source budget truncated or exhausted the accepted results.

## Not implemented yet

- Concrete LLM provider (Ollama or hosted API)
- Concrete web search provider and page reader
- Evidence collection, citation integrity checks, and research reflection
- CLI composition in `main.py`
- Provider failure recovery and provider-level retry policy

Passing the tests does not mean that end-to-end web research is available yet; the
project still needs concrete provider implementations and composition wiring.


## Self-Correction

The agent validates the model's final response against the `ResearchReport` Pydantic schema. If the response is empty or invalid, it can request a corrected JSON response using bounded validation feedback. Correction attempts are limited by both `SelfCorrectionPolicy.max_attempts` and the remaining `ResearchRunLimits.max_iterations` budget. Tool calls are not executed during this correction phase. If correction is exhausted, the agent returns an `INCOMPLETE` report and records `CORRECTION_EXHAUSTED` as the stop reason.
