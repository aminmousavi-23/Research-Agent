# Testing Guide

## Default suite

Install the development extra, then run `python -m pytest -q`. The suite covers Pydantic decision invariants, LangChain agent tool execution and structured output, retrieval continuation, source and call budgets, transient retry, Wikipedia request mapping and response parsing, settings precedence, and overall timeout cancellation. Fake LangChain chat messages keep tests deterministic and offline.

## Quality checks

Run `ruff check src tests`, `ruff format --check src tests`, and `mypy src`. These checks are configured in `pyproject.toml` and do not require a model endpoint.

## Test design

Use `ScriptedChatModel` to exercise the real `create_agent` orchestration with scripted LangChain messages. Use fake `SearchProvider` implementations for application policy. Use `httpx.MockTransport` when checking MediaWiki URL, query, headers, response mapping, and errors. Each test should assert user-visible report state or a meaningful bound/counter. Do not test against live Wikipedia in the default suite.

## External smoke tests

No live-service smoke module is included yet. A future opt-in test should use an explicit environment flag and document whether it makes a billable model call. Do not treat a successful mock test as evidence of model quality or factual citation support.
