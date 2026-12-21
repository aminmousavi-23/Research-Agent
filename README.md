# Simple Research Agent

A bounded, provider-agnostic research agent with a framework-free ReAct loop,
local Ollama or OpenAI-compatible chat, and live article search via Wikipedia's
MediaWiki API.

## Requirements

- Python 3.12 or newer
- Pydantic 2.x and HTTPX (installed by `pip install -e .`)
- Ollama with a tool-capable model, or an OpenAI-compatible Chat Completions API
  with a tool-capable model and API key, for live research only

## Setup (Windows PowerShell)

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

If Python 3.14 is not installed, replace `3.14` with an installed Python version that is 3.12 or newer.

## Configure and run

From the repository root, copy `.env.example` to `.env` (`cp .env.example .env`
on Bash or `Copy-Item .env.example .env` on PowerShell). Choose one mode:

**Local Ollama** — defaults to `llama3.2:3b`; no API key needed:

```dotenv
LLM_PROVIDER=local
LLM_MODEL=llama3.2:3b
OLLAMA_HOST=http://127.0.0.1:11434
```

Start Ollama (`ollama serve` if not already running) and run
`ollama pull llama3.2:3b` before the first use.

**OpenAI-compatible API** — choose a model that supports function calling:

```dotenv
LLM_PROVIDER=openai_compatible
LLM_MODEL=gpt-4.1-mini
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=
```

Set `OPENAI_API_KEY` privately in `.env`, or inject it as a process environment
variable from your secret manager. For another provider, set its model ID and
API base URL (include `/v1` if required by that provider; don't include
`/chat/completions`, which the adapter appends). HTTPS is required for non-loopback
URLs. Your configured remote service receives questions, conversation context,
and Wikipedia search excerpts; use an endpoint you trust. Remote calls can incur
charges. Do not commit `.env`; `.gitignore` excludes it and `.env.*` variants
except `.env.example`. If using `--env-file`, use a name such as `.env.staging`
to stay covered by `.gitignore`.

```powershell
python -m research_agent.main "How do rain gardens reduce runoff?"
```

The CLI reads `.env` from the current directory unless `--env-file PATH` is supplied.
For the same setting, precedence is CLI override (where available), process
environment, `.env`, then default. `--model` works in either mode; `--ollama-host`
and the older `OLLAMA_MODEL` fallback only apply in local mode. For example,
`LLM_MODEL` takes priority over the legacy `OLLAMA_MODEL`. With no configuration
file or environment overrides, local Ollama is used. The CLI prints one JSON
`ResearchReport`, which can be `completed` or `incomplete`.

## Run tests

From the repository root:

```powershell
python -m unittest discover -s test -p "test_*.py" -v
```

### Milestone 6 — Offline integration tests

```powershell
python -m unittest test.test_integration -v
```

The integration suite wires the real `ResearchOrchestrator`, `ResearchAgent`,
`ToolDispatcher`, policies, and domain models together. A scripted LLM and a fake
search provider replace external services. The production `SearchTool` connects
the provider to the dispatcher. No network, API keys, or model downloads are needed.

The scenarios cover a transient search retry and cited report, duplicate and
over-budget sources, invalid arguments exhausting the search budget, correction
with search context preserved, and cancellation of an in-flight search by the
orchestrator's deadline. The cited report is scripted test data, not a check of
real model output or independent citation verification.

### Milestone 7 — Ollama LLM adapter

`OllamaLLMProvider` implements the existing `LLMProvider` contract using Ollama's
native, non-streaming `POST /api/chat` endpoint. To use it instead of a fake LLM:

```python
from research_agent.application.agent import ResearchAgent
from research_agent.application.tools import ToolDispatcher
from research_agent.infrastructure.llm.ollama import OllamaLLMProvider

llm = OllamaLLMProvider("llama3.2:3b", timeout_seconds=120)
agent = ResearchAgent(llm, ToolDispatcher([]))
```

This example registers no tools. The base URL defaults to `http://127.0.0.1:11434`
and can be overridden with `base_url=`. Tool schemas, assistant tool calls, and
ordered tool results are converted to Ollama's native format. The adapter
assigns internal call IDs; on the wire, tool results use `tool_name` rather than
those IDs. If the caller supplies an `httpx.AsyncClient` through `client=`, the
caller owns its lifetime. There are no adapter-level retries. Callers can catch
`OllamaError` for transport, timeout, HTTP status, or response-validation failures.
The provider's per-request timeout is separate from the orchestrator's deadline;
when using the orchestrator, size `ResearchRunLimits.max_execution_seconds` for
all model turns and any cold model load.

The standard test suite runs Ollama adapter tests with simulated HTTP responses.
To verify a **real model** separately, start `ollama serve` if Ollama is not
already running, then run the following from the repository root (PowerShell):

```powershell
ollama pull llama3.2:3b
$env:RUN_OLLAMA_SMOKE = "1"
python -m unittest test.test_ollama_live -v
Remove-Item Env:RUN_OLLAMA_SMOKE
```

Bash equivalent after pulling the model:

```bash
RUN_OLLAMA_SMOKE=1 python -m unittest test.test_ollama_live -v
```

Optional environment settings for the live test: `OLLAMA_HOST` (absolute HTTP(S)
base URL), `OLLAMA_MODEL` (installed model with tool support), and
`OLLAMA_TIMEOUT_SECONDS` (per request, default 120). The test checks that the
model requests a local test tool and uses the code returned in its tool result.
It does not perform a web search. Small models can fail to follow the test's
instructions; if that happens, try a larger tool-capable model.

### Milestone 8 — Live article search

The search provider needs network access to Wikipedia, but no API key. This is
**Wikipedia article search, not general web search**; it sends tool queries to
Wikipedia and returns titles, short plain-text excerpts and URLs, without opening
the articles. Choose `--wiki-language fa` to search Persian Wikipedia and
`--report-language Persian` to request a Persian report:

```powershell
python -m research_agent.main --wiki-language fa --report-language Persian "باغ بارانی چگونه رواناب را کاهش می‌دهد؟"
```

For deployments, set `WIKIPEDIA_USER_AGENT` to a descriptive ASCII user agent with
a project URL or operator contact, in line with the Wikimedia user-agent policy.

To test live search independently of Ollama, run this opt-in test with a scripted
LLM that sends a real query through the agent and cites a returned result:

```powershell
$env:RUN_WIKIPEDIA_SMOKE = "1"
python -m unittest test.test_wikipedia.LiveWikipediaSearchTests -v
Remove-Item Env:RUN_WIKIPEDIA_SMOKE
```

On Bash: `RUN_WIKIPEDIA_SMOKE=1 python -m unittest test.test_wikipedia.LiveWikipediaSearchTests -v`.
The separate Ollama smoke test above uses the configured real model, not a search backend.

### Milestone 9 — End-to-end validation

The offline suite runs the real CLI and both LLM adapters against simulated HTTP
responses. It verifies provider selection, auth placement, function-call history,
and a report citing the returned search result. Search retries and run limits
remain covered by the integration suite. Neither LLM adapter retries model calls.

To run two real research cases (English and Persian), first configure `.env` for
the provider you want to test, then run from the project root:

```powershell
$env:RUN_RESEARCH_LIVE = "1"
python -m unittest test.test_research_live -v
Remove-Item Env:RUN_RESEARCH_LIVE
```

Bash: `RUN_RESEARCH_LIVE=1 python -m unittest test.test_research_live -v`.
The test prints elapsed time, report status, and source count per case. It checks
that the reports are completed, that each finding cites a listed source, and
that sources belong to the selected Wikipedia edition. This doesn't establish
whether a cited article supports a claim: for quality review, read the findings,
follow the links, and check that the report acknowledges gaps in the evidence.
Each research run has a 240-second overall deadline and model calls have a
120-second deadline apiece. Run the test once per provider to compare them.

## Current architecture

```text
src/research_agent/
  application/
    agent.py          # Framework-free bounded ReAct loop
    orchestrator.py   # Request entry point and overall execution timeout
    policies.py       # Run limits, stop reasons, retry, correction, uncertainty policies
    state.py          # Typed research state and execution counters
    tools.py          # Tool registry, categories, argument validation
  domain/
    contracts.py      # Provider interfaces (Protocols)
    llm.py            # Provider-neutral LLM message/tool models
    models.py         # Research domain models and evidence assessment contract
  infrastructure/
    llm/
      ollama.py           # Native async Ollama chat adapter
      openai_compatible.py # Async Chat Completions adapter
    researcher/
      wikipedia.py   # Wikipedia article search adapter
      search_tool.py # SearchProvider to agent tool bridge
  config.py           # .env and process-environment settings
  main.py             # CLI: selected LLM + Wikipedia + bounded orchestration

test/
  test_agent.py
  test_cli.py
  test_configured_research.py # Offline CLI validation for both provider modes
  test_integration.py # Offline orchestrator → agent → tools → fake providers
  test_llm.py
  test_model.py
  test_ollama.py      # Offline adapter and HTTP error tests
  test_ollama_live.py # Opt-in real Ollama tool round trip
  test_openai_compatible.py # Offline protocol and failure-path tests
  test_orchestrator.py
  test_research_live.py # Opt-in real model + real search validation
  test_wikipedia.py  # Offline adapter tests and opt-in live Wikipedia search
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

- General web search and full-page reading
- Evidence extraction, citation integrity checks, and research reflection
- LLM failure recovery and model-call retry policy
- Automated validation that cited articles support individual findings


## Self-Correction

The agent validates the model's final response against the `ResearchReport` Pydantic schema. If the response is empty or invalid, it can request a corrected JSON response using bounded validation feedback. Correction attempts are limited by both `SelfCorrectionPolicy.max_attempts` and the remaining `ResearchRunLimits.max_iterations` budget. Tool calls are not executed during this correction phase. If correction is exhausted, the agent returns an `INCOMPLETE` report and records `CORRECTION_EXHAUSTED` as the stop reason.


## Uncertainty Handling

Every `ResearchReport` must include an `uncertainty` assessment with:

- `status`: `sufficient`, `insufficient`, `conflicting`, `ambiguous`, or `missing`.
- `decision`: `answer`, `retrieve_more`, `qualify`, `ask_user`, or `abstain`.
- `rationale`: a concise explanation for the assessment.
- `missing_information`: information gaps, when known.
- `suggested_queries`: required when the decision is `retrieve_more`.
- `clarification_question`: required when the decision is `ask_user`.

The agent handles decisions as follows:

- `answer`: return the report as completed. The schema requires `sufficient` evidence status.
- `retrieve_more`: continue the ReAct loop with bounded suggested queries, if a search tool and all run budgets remain available.
- `qualify`: return the report with its uncertainty rationale added to limitations.
- `ask_user`: return an incomplete report containing the clarification question in limitations. The caller must present that question and start a new run with the clarified request.
- `abstain`: return an incomplete report and remove findings to avoid presenting unsupported conclusions.

`UncertaintyPolicy.max_retrieval_rounds` bounds model-directed retrieval rounds. Existing `max_iterations`, `max_search_calls`, `max_sources`, and `max_execution_seconds` remain hard execution limits. If retrieval is requested after a relevant budget is exhausted, the agent downgrades to a qualified partial answer only when cited findings exist; otherwise it abstains. If no search tool is registered, the stop reason is `retrieval_unavailable`.

**Important limitation:** this milestone implements a structured, model-reported assessment and bounded control flow. It does not independently prove that evidence is accurate or sufficient. The current project stores search-result metadata/snippets, but concrete page reading and evidence extraction are not implemented yet. `Pydantic` validation guarantees that the returned data conforms to the declared schema; it does not establish factual truth.
