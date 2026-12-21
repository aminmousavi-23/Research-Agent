import asyncio
import json

from pydantic import ValidationError

from ..domain.contracts import LLMProvider
from ..domain.llm import LLMMessage, LLMRequest, LLMRole, ToolCall
from ..domain.models import (
    ResearchReport,
    ResearchStatus,
    SearchResponse,
)
from .policies import AgentStopReason, ResearchRunLimits, RetryPolicy
from .state import ResearchState
from .tools import RetryableToolError, ToolDispatcher


# region Research Agent

class ResearchAgent:
    def __init__(
        self,
        llm: LLMProvider,
        tool_dispatcher: ToolDispatcher,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        self._llm = llm
        self._tool_dispatcher = tool_dispatcher
        self._retry_policy = retry_policy or RetryPolicy()

    async def run(
        self,
        state: ResearchState,
        *,
        limits: ResearchRunLimits,
    ) -> ResearchState:
        messages = self._create_initial_messages(state)
        state.setdefault("search_queries", [])
        state.setdefault("search_results", [])
        state.setdefault("search_call_count", 0)
        state.setdefault("tool_attempt_count", 0)
        state.setdefault("tool_retry_count", 0)
        # Derive this counter from the source collection to avoid stale state.
        state["source_count"] = self._count_unique_sources(state)

        for iteration in range(limits.max_iterations):
            state["iteration_count"] = iteration + 1

            response = await self._llm.generate(
                LLMRequest(
                    messages=messages,
                    tools=self._tool_dispatcher.definitions,
                )
            )

            assistant_message = response.message
            messages.append(assistant_message)

            if not assistant_message.tool_calls:
                report = self._parse_final_report(assistant_message.content)
                state["final_report"] = report
                state["status"] = report.status
                state["stop_reason"] = AgentStopReason.FINAL_RESPONSE
                return state

            # Do not execute tools when no model iteration remains to observe them.
            if iteration + 1 >= limits.max_iterations:
                break

            for tool_call in assistant_message.tool_calls:
                result = await self._execute_tool_call(
                    tool_call=tool_call,
                    state=state,
                    limits=limits,
                )
                messages.append(
                    LLMMessage(
                        role=LLMRole.TOOL,
                        tool_call_id=tool_call.id,
                        tool_name=tool_call.name,
                        content=result,
                    )
                )

        report = self._create_incomplete_report(
            reason="The agent reached its maximum iteration limit."
        )
        state["final_report"] = report
        state["status"] = report.status
        state["stop_reason"] = AgentStopReason.MAX_ITERATIONS
        return state

    # endregion

    # region Tool Execution and Budget Enforcement

    async def _execute_tool_call(
        self,
        *,
        tool_call: ToolCall,
        state: ResearchState,
        limits: ResearchRunLimits,
    ) -> str:
        if not self._tool_dispatcher.is_search_tool(tool_call.name):
            return await self._execute_with_retry(tool_call, state)

        if state["search_call_count"] >= limits.max_search_calls:
            return self._tool_dispatcher.error_result(
                error_type="search_call_limit_reached",
                message=(
                    "The maximum number of search calls has been reached. "
                    "Use the evidence already collected or produce a qualified answer."
                ),
            )

        if state["source_count"] >= limits.max_sources:
            return self._tool_dispatcher.error_result(
                error_type="source_limit_reached",
                message=(
                    "The maximum number of unique sources has been reached. "
                    "Do not request more search results."
                ),
            )

        # Count dispatched search attempts, including invalid arguments/errors,
        # so repeated malformed calls cannot bypass the search budget.
        state["search_call_count"] += 1
        raw_result = await self._execute_with_retry(tool_call, state)
        return self._accept_search_result(raw_result, state, limits)

    async def _execute_with_retry(
        self,
        tool_call: ToolCall,
        state: ResearchState,
    ) -> str:
        """Execute a tool with bounded retries for explicitly transient failures."""
        policy = self._retry_policy
        delay = min(
            policy.initial_delay_seconds,
            policy.max_delay_seconds,
        )

        for attempt in range(policy.max_retries + 1):
            state["tool_attempt_count"] += 1
            try:
                return await asyncio.wait_for(
                    self._tool_dispatcher.execute(tool_call),
                    timeout=policy.tool_timeout_seconds,
                )
            except (RetryableToolError, TimeoutError, ConnectionError) as exc:
                if attempt >= policy.max_retries:
                    return self._tool_dispatcher.error_result(
                        error_type="tool_retry_exhausted",
                        message=(
                            f"Tool '{tool_call.name}' failed after "
                            f"{attempt + 1} attempts: {type(exc).__name__}."
                        ),
                    )

                state["tool_retry_count"] += 1
                if delay > 0:
                    await asyncio.sleep(delay)
                delay = min(
                    delay * policy.backoff_multiplier,
                    policy.max_delay_seconds,
                )

        raise RuntimeError("Unreachable retry state.")

    def _accept_search_result(
        self,
        raw_result: str,
        state: ResearchState,
        limits: ResearchRunLimits,
    ) -> str:
        try:
            result_payload = json.loads(raw_result)
        except json.JSONDecodeError:
            result_payload = None

        # Preserve dispatcher errors such as invalid_arguments instead of
        # treating them as malformed SearchResponse payloads.
        if isinstance(result_payload, dict) and result_payload.get("ok") is False:
            return raw_result

        try:
            search_response = SearchResponse.model_validate_json(raw_result)
        except ValidationError:
            return self._tool_dispatcher.error_result(
                error_type="invalid_search_response",
                message=(
                    "The search tool must return JSON matching SearchResponse. "
                    "No sources from this response were accepted."
                ),
            )

        known_source_ids = {
            result.source_id for result in state["search_results"]
        }
        remaining_capacity = max(0, limits.max_sources - len(known_source_ids))
        accepted_results = []
        rejected_results = False

        for result in search_response.results:
            if result.source_id in known_source_ids:
                continue

            if len(accepted_results) >= remaining_capacity:
                rejected_results = True
                continue

            known_source_ids.add(result.source_id)
            accepted_results.append(result)

        state["search_results"].extend(accepted_results)
        state["source_count"] = len(known_source_ids)

        if search_response.query not in state["search_queries"]:
            state["search_queries"].append(search_response.query)

        normalized_response = SearchResponse(
            query=search_response.query,
            results=accepted_results,
            limit_reached=(
                search_response.limit_reached
                or rejected_results
                or state["source_count"] >= limits.max_sources
            ),
        )
        return normalized_response.model_dump_json()

    @staticmethod
    def _count_unique_sources(state: ResearchState) -> int:
        return len(
            {result.source_id for result in state.get("search_results", [])}
        )

    # endregion

    # region Message Construction

    def _create_initial_messages(
        self,
        state: ResearchState,
    ) -> list[LLMMessage]:
        request = state["request"]

        system_message = LLMMessage(
            role=LLMRole.SYSTEM,
            content=(
                "You are a research agent. "
                "Use the available tools to gather reliable evidence. "
                "Do not invent sources or citations. "
                "If evidence is insufficient, report the limitations. "
                "When research is complete, return a valid JSON object "
                "matching the ResearchReport schema. "
                "Do not wrap the JSON in Markdown code fences. "
                f"Write the report in {request.preferred_language}."
            ),
        )
        user_message = LLMMessage(
            role=LLMRole.USER,
            content=request.question,
        )
        return [system_message, user_message]

    # endregion

    # region Final Report Handling

    def _parse_final_report(self, content: str | None) -> ResearchReport:
        if content is None:
            return self._create_incomplete_report(
                reason="The model returned an empty final response."
            )

        try:
            return ResearchReport.model_validate_json(content)
        except ValidationError:
            return self._create_incomplete_report(
                reason="The model returned an invalid ResearchReport JSON payload."
            )

    def _create_incomplete_report(self, *, reason: str) -> ResearchReport:
        return ResearchReport(
            status=ResearchStatus.INCOMPLETE,
            summary="Research could not be completed successfully.",
            findings=[],
            sources=[],
            limitations=[reason],
        )

    # endregion

# endregion
