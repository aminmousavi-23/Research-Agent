from typing import Protocol

from pydantic import ValidationError

from ..domain.contracts import LLMProvider
from ..domain.llm import (
    LLMMessage,
    LLMRequest,
    LLMRole,
    ToolCall,
    ToolDefinition,
)
from ..domain.models import ResearchReport, ResearchStatus
from .policies import ResearchRunLimits
from .state import ResearchState


# region Tool Dispatcher Contract

class ToolDispatcher(Protocol):
    @property
    def definitions(self) -> list[ToolDefinition]:
        ...

    async def execute(self, tool_call: ToolCall) -> str:
        ...


# endregion


# region Research Agent

class ResearchAgent:
    def __init__(
            self,
            llm: LLMProvider,
            tool_dispatcher: ToolDispatcher,
    ) -> None:
        self._llm = llm
        self._tool_dispatcher = tool_dispatcher

    async def run(
            self,
            state: ResearchState,
            *,
            limits: ResearchRunLimits,
    ) -> ResearchState:
        messages = self._create_initial_messages(state)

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
                return state

            # Do not execute tools when no model iteration remains to observe them.
            if iteration + 1 >= limits.max_iterations:
                break

            for tool_call in assistant_message.tool_calls:
                result = await self._tool_dispatcher.execute(tool_call)
                messages.append(
                    LLMMessage(
                        role=LLMRole.TOOL,
                        tool_call_id=tool_call.id,
                        content=result,
                    )
                )

        report = self._create_incomplete_report(
            reason="The agent reached its maximum iteration limit."
        )
        state["final_report"] = report
        state["status"] = report.status
        return state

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
