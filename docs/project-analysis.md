# Source Project Analysis

## Scope and evidence

The reference is the read-only `research_agent` repository at `E:\Projects\AI-Projects\research_agent`. Inspection covered its Python package, all tests, README, `pyproject.toml`, `.env.example`, `requirements.txt`, and Git status. The source status at inspection already contained modifications to `.idea/misc.xml` and `.idea/research-agent.iml`; those pre-existing changes are not part of this project and must remain untouched. `.env` was not read.

The repository uses a `src` layout and Python 3.14.6, Pydantic 2, HTTPX, and python-dotenv. Its implementation has no agent-framework dependency in its project metadata; the application manually implements the ReAct loop. It has Ollama-native and OpenAI-compatible Chat Completions adapters. Search uses Wikipedia's MediaWiki Action API and returns snippets and article URLs without fetching article pages.

## Architecture and responsibilities

- `domain/models.py` defines strict Pydantic domain types for requests, search results, source documents, evidence, citations, reports, and uncertainty. Decision-specific validators require sufficient evidence for `answer`, suggested queries for `retrieve_more`, a clarification question for `ask_user`, and incomplete status for `ask_user` and `abstain`.
- `domain/llm.py` defines provider-neutral messages, tool calls, tool definitions, requests, and responses. `domain/contracts.py` defines async protocols for LLM, search, and page-reading providers and distinguishes transient search errors.
- `application/agent.py` owns the bounded tool-calling loop, report validation and correction, uncertainty decisions, retrieval continuation, retry/backoff, tool and source budgets, deduplication, and terminal status.
- `application/tools.py` validates tool registrations and arguments with Pydantic, maps tools by name, and serializes unknown-tool and invalid-argument results as structured JSON.
- `application/policies.py` holds positive run limits and retry, correction, and uncertainty policies. `state.py` describes the mutable per-run state and counters.
- `application/orchestrator.py` initializes state, enforces the overall async deadline, and returns a safe incomplete report on its own timeout while allowing provider-level timeouts to propagate.
- `infrastructure/llm/ollama.py` maps provider-neutral conversations to Ollama `/api/chat`, assigns local tool-call IDs, validates responses, and maps transport, timeout, HTTP, and malformed-response failures to safe exceptions.
- `infrastructure/llm/openai_compatible.py` maps conversations to Chat Completions, sends bearer authentication, validates tool-call JSON, uses a bounded timeout, disables redirects, and omits response bodies from errors.
- `infrastructure/researcher/wikipedia.py` validates language, request values, and API responses; strips HTML from snippets; produces stable language/page IDs; identifies truncated results; and never follows result URLs. `search_tool.py` bridges the provider to the dispatcher and marks only transient failures as retryable.
- `config.py` resolves CLI override, process environment, dotenv file, and defaults without mutating process environment, and wraps API keys in `SecretStr`. `main.py` composes dependencies and exposes JSON through the CLI.

## Execution lifecycle

The CLI validates a request and loads settings, constructs the selected LangChain chat model and Wikipedia provider, registers the search tool, and invokes the application orchestrator. The agent supplies system/user instructions and tool schemas to the model. Each assistant tool call is validated and run asynchronously; the observation is appended to model history. Search attempts, unique sources, model turns, tool attempts, and retry attempts are counted. The final response is parsed as `ResearchReport`; invalid output can trigger bounded correction turns without running tools. A valid uncertainty decision answers, asks for clarification, abstains, qualifies, or requests another bounded research round. The orchestrator's timeout covers the full run.

## Behavioral guarantees found in the tests

The tests establish these expectations: tool messages require IDs, names, and content; invalid tool arguments and unknown tools become structured observations; unexpected tool failures propagate; transient search failures retry with bounded exponential backoff and per-attempt timeout; non-transient errors do not retry; invalid search JSON is rejected; duplicate source IDs do not consume capacity; malformed search attempts consume search-call budget; no final-turn tool call is executed without another model turn; invalid reports receive bounded correction while preserving history; tool calls are refused during correction; uncertainty actions follow the declared policy and exhausted retrieval falls back to a cited qualified partial answer or abstention; the overall deadline cancels in-flight search; provider adapters reject unsafe endpoints and malformed messages and do not expose server response bodies; CLI provider selection and setting precedence are covered. Real Ollama, real Wikipedia, and real-model research tests are opt-in.

## Test and configuration inventory

The source has 16 Python test modules: agent, CLI, configured CLI/offline research, integration, LLM message models, domain models, Ollama adapter, live Ollama, OpenAI-compatible adapter, orchestrator, live research, tool retry, self-correction, tool dispatch, uncertainty, and Wikipedia. The default standard library `unittest` discovery excludes external live checks unless their environment flags are set. Tests use fake providers, HTTPX mock transports, scripted model output, and `IsolatedAsyncioTestCase`.

`pyproject.toml` declares `httpx`, Pydantic, and python-dotenv. `requirements.txt` is an environment freeze and also lists LangChain integration packages; it is not the project's dependency manifest. `.env.example` documents provider, model, Ollama host, OpenAI endpoint/key, and optional Wikipedia user agent. Defaults select local Ollama.

## Gaps and migration implications

`documents`, `evidence`, `SourceDocument`, `ResearchEvidence`, and `PageReader` are declared for extension but no page-reading or evidence-extraction feature is implemented. The uncertainty assessment is model-reported and schema-validated; it does not verify evidence truth or whether citations support claims. There is no general web search, model retry policy, persisted run state, or citation verifier. The LangChain project must retain the existing user-visible workflow and safety bounds while clearly preserving these limits. Provider adapters should use LangChain's maintained `ChatOllama` and `ChatOpenAI`; agent/tool orchestration should use `create_agent`, not a second hand-written model/tool loop.
