# Configuration

Settings are loaded by `Settings.load`. Values resolve in this order: CLI override, process environment, dotenv file, default. The default dotenv path is `.env` in the current working directory; `--env-file` selects another file. Loading does not mutate the process environment. API keys use Pydantic `SecretStr` and are not included in settings representations.

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `local` | `local` or `openai_compatible` |
| `LLM_MODEL` | empty | Model name; local mode falls back to `OLLAMA_MODEL` then `llama3.2:3b`; OpenAI-compatible mode requires it unless `--model` is supplied |
| `OLLAMA_MODEL` | `llama3.2:3b` | Legacy local-only model fallback |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama base URL |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible API base URL |
| `OPENAI_API_KEY` | none | Required secret in OpenAI-compatible mode |
| `LLM_TIMEOUT_SECONDS` | `120` | Per-model-request timeout; finite and positive |
| `WIKIPEDIA_LANGUAGE` | `en` | Wikipedia language edition, such as `en` or `fa` |
| `WIKIPEDIA_USER_AGENT` | project default | Printable ASCII HTTP User-Agent |

CLI arguments: positional research question; `--env-file`, `--model`, `--ollama-host`, `--wiki-language`, `--report-language`, and `--include-metrics`. The Ollama host override is valid only in local mode. Ollama URLs can use HTTP or HTTPS. OpenAI-compatible URLs require HTTPS except for loopback. Both provider URL types must be absolute and cannot include user information, query parameters, or fragments. Put real secrets only in ignored `.env` or a process-level secret injection mechanism.
