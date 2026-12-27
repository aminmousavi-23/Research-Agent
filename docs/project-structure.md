# Project Structure

```text
research_agent/
├── src/research_agent/
│   ├── application/
│   │   ├── agent.py          # create_agent and uncertainty policy
│   │   ├── orchestrator.py   # whole-run timeout and result
│   │   └── tools.py          # bounded Wikipedia StructuredTool and metrics
│   ├── domain/
│   │   ├── contracts.py      # async search-provider contract
│   │   ├── models.py         # request, evidence, source, report models
│   │   └── policies.py       # limits and stop reasons
│   ├── infrastructure/
│   │   ├── llm.py            # ChatOpenAI / ChatOllama factory
│   │   └── wikipedia.py      # MediaWiki search adapter
│   ├── presentation/
│   │   ├── runtime.py        # shared provider and orchestration composition
│   │   ├── cli.py            # argument parsing and JSON output
│   │   └── streamlit_app.py  # interactive research workspace
│   └── main.py               # python -m entry point
├── tests/                    # deterministic unit and agent integration tests
├── docs/
│   ├── adr/                  # architecture decisions
│   └── features/             # behavior and extension notes
├── .env.example
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md
```

The source uses a `src` layout. Production modules never import test modules. Tests use fakes at the model and provider boundaries and HTTPX mock transports for API mapping.
