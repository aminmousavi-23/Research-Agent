# Feature Inventory

| Capability | Source behavior | New project treatment |
|---|---|---|
| Request and report domain | Pydantic request, evidence assessment, findings, citations, source references and report status | Preserve validated models and decision invariants |
| ReAct research | Model can call registered async search tools and inspect observations | LangChain `create_agent` with native tool loop |
| LLM providers | Local Ollama and OpenAI-compatible API | LangChain `ChatOllama` and `ChatOpenAI` selectable by configuration |
| Wikipedia search | Search one language edition; snippets and URLs only | Preserve MediaWiki API behavior and provider boundary |
| Tool registration | Unique names, Pydantic argument validation, async execution | LangChain `BaseTool`/`StructuredTool` registration and validated schemas |
| Search budgets | Bound search calls and accepted unique sources; duplicates are free | Preserve application-level counters and tool wrappers |
| Iterations | Bound model/tool turns and don't run a tool on the final turn | Configure agent middleware/model-call cap and enforce app run cap |
| Tool retry | Retry only transient failures/timeouts with bounded backoff | Preserve explicit retry policy around provider operation |
| Overall timeout | Cancel whole run and return incomplete report | Preserve `asyncio.timeout` orchestration boundary |
| Invalid final output | Validate and attempt bounded correction; correction has no tools | Use Pydantic schema/structured output and bounded repair path |
| Uncertainty | Answer, retrieve more, qualify, ask user, or abstain | Preserve all decisions and bounded retrieval behavior |
| Configuration | Dotenv + process environment + CLI overrides; secret redaction | Validated Pydantic settings and explicit factory configuration |
| Logging | Standard output JSON and safe CLI errors; no structured app logger | Add structured Python logging without logging secrets or prompts |
| Live checks | Opt-in actual Ollama, Wikipedia, and model research | Keep external checks separately gated; offline tests are default |
| Page reading/evidence extraction | Types/protocols exist, feature not implemented | Remains a documented planned extension, not claimed as parity feature |

The new project uses LangChain for model and agent orchestration and does not depend on the source directory at runtime.
