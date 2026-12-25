# Feature: LangChain Agent Orchestration

## Purpose and problem

Run a bounded research conversation in which the model can request a search, read its observation, and produce a validated report. This replaces the source project's manually coded ReAct loop.

## Responsibilities

`application/agent.py` builds a LangChain `create_agent`, registers tools, selects `ToolStrategy(ResearchReport)`, applies `ModelCallLimitMiddleware`, and applies the report's uncertainty decision. `application/orchestrator.py` owns the whole-run deadline.

## Workflow and interactions

The agent receives the question and system prompt. LangChain binds tools to the model, executes any returned tool calls, and adds tool observations to messages. A structured response is validated, then the application either returns it or begins another bounded cycle for `retrieve_more`.

## LangChain components and implementation details

Uses `create_agent`, `ToolStrategy`, and `ModelCallLimitMiddleware`. A companion `AgentMiddleware` counts turns and prevents external tools from running on the final permitted turn. The cycle cap is the remaining run-wide model-call count. Suggested retrieval queries and accepted search results are passed to a follow-up cycle. No custom LangGraph graph is authored.

## Errors and edge cases

Missing structured output at the call limit returns an incomplete report. Correction errors stop at `SelfCorrectionPolicy.max_attempts`. A final report can request retrieval after search/source/cycle budgets are exhausted; it then qualifies a cited partial answer or abstains. Cancellation is handled at the orchestrator boundary.

## Testing

`tests/test_agent.py` scripts actual model messages through the real LangChain agent runtime and asserts tool execution, structured output, decision handling, and retrieval continuation.

## Extension

Register a new `BaseTool` or `StructuredTool` at composition. Keep cross-tool or cross-cycle policy here and provider I/O in infrastructure.
