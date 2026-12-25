# Feature: Structured Research Reports

## Purpose and problem

Return a machine-readable report that has a stable schema and explicit evidence uncertainty rather than relying on free-form prose or JSON fences.

## Responsibilities

`domain/models.py` defines the Pydantic report and decision rules. `application/agent.py` asks LangChain for structured output and bounds correction attempts.

## Workflow and interactions

`ToolStrategy(ResearchReport)` exposes a schema tool to the chat model and returns `structured_response`. LangChain feeds schema errors back to the model through the supplied bounded handler. The application validates the returned object as `ResearchReport` before applying decisions.

## LangChain components

Uses `ToolStrategy` with the Pydantic `ResearchReport` schema and `create_agent`.

## Implementation details

Nested types validate enum values, required decision context, and status/decision compatibility. Structured output is provider-neutral and works through tool calling.

## Errors and edge cases

An invalid response may consume correction calls and the overall model-call budget. Exhaustion returns an incomplete abstention report. A valid schema does not establish factual truth, evidence sufficiency, or that cited sources support a claim.

## Testing

`tests/test_domain.py` checks model invariants; `tests/test_agent.py` checks valid structured output through the agent.

## Extension

Add fields with Pydantic constraints and update prompt, feature docs, tests, and any persisted/report consumers together.
