# Roadmap

## Implemented

- LangChain `create_agent` ReAct tool cycle and structured Pydantic reports.
- Ollama and OpenAI-compatible model construction.
- Wikipedia article search, snippet cleanup, source IDs, and links.
- Run-wide model, search, source, retry, correction, and timeout bounds.
- Uncertainty-directed follow-up, qualification, clarification, and abstention.
- Offline deterministic tests, typed configuration, and CLI JSON output.

## Planned

- Optional page reading and source document normalization.
- Evidence extraction and automated citation membership/support checks.
- Additional search providers behind the existing search contract.
- A model-call failure retry policy with explicit idempotency and deadline rules.
- Optional LangSmith tracing with explicit opt-in and prompt-data handling guidance.
- Opt-in real-provider smoke tests with clear cost and network behavior.

These items are future work and are not represented as available features.
