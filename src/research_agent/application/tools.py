import json
from enum import StrEnum
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from ..domain.llm import ToolCall, ToolDefinition

ArgumentsT = TypeVar("ArgumentsT", bound=BaseModel)


class RetryableToolError(Exception):
    """Raised by a tool adapter when a failure may succeed on retry."""


class ToolCategory(StrEnum):
    SEARCH = "search"
    OTHER = "other"


class ResearchTool(Protocol[ArgumentsT]):
    @property
    def name(self) -> str:
        ...

    @property
    def description(self) -> str:
        ...

    @property
    def category(self) -> ToolCategory:
        ...

    @property
    def arguments_model(self) -> type[ArgumentsT]:
        ...

    async def execute(self, arguments: ArgumentsT) -> str:
        ...


class ToolDispatcher:
    def __init__(self, tools: list[ResearchTool[Any]]) -> None:
        self._tools: dict[str, ResearchTool[Any]] = {}

        for tool in tools:
            if not tool.name.strip():
                raise ValueError("Tool name cannot be empty.")

            if not tool.description.strip():
                raise ValueError(
                    f"Tool '{tool.name}' must have a description."
                )

            if tool.name in self._tools:
                raise ValueError(f"Duplicate tool name: '{tool.name}'.")

            if not isinstance(tool.category, ToolCategory):
                raise TypeError(
                    f"Tool '{tool.name}' must declare a valid ToolCategory."
                )

            if not issubclass(tool.arguments_model, BaseModel):
                raise TypeError(
                    f"Tool '{tool.name}' must use a Pydantic model "
                    "for its arguments."
                )

            self._tools[tool.name] = tool

    @property
    def definitions(self) -> list[ToolDefinition]:
        return [
            ToolDefinition(
                name=tool.name,
                description=tool.description,
                parameters=tool.arguments_model.model_json_schema(),
            )
            for tool in self._tools.values()
        ]

    def is_search_tool(self, tool_name: str) -> bool:
        tool = self._tools.get(tool_name)
        return tool is not None and tool.category == ToolCategory.SEARCH

    async def execute(self, tool_call: ToolCall) -> str:
        tool = self._tools.get(tool_call.name)

        if tool is None:
            return self._error_result(
                error_type="unknown_tool",
                message=f"Tool '{tool_call.name}' is not registered.",
            )

        try:
            validated_arguments = tool.arguments_model.model_validate(
                tool_call.arguments
            )
        except ValidationError as exc:
            validation_errors = [
                {
                    "location": error["loc"],
                    "message": error["msg"],
                    "type": error["type"],
                }
                for error in exc.errors()
            ]

            return self._error_result(
                error_type="invalid_arguments",
                message="Tool arguments failed validation.",
                details=validation_errors,
            )

        result = await tool.execute(validated_arguments)

        if not isinstance(result, str):
            raise TypeError(f"Tool '{tool.name}' must return a string.")

        return result

    @staticmethod
    def error_result(*, error_type: str, message: str) -> str:
        return ToolDispatcher._error_result(
            error_type=error_type,
            message=message,
        )

    @staticmethod
    def _error_result(
        *,
        error_type: str,
        message: str,
        details: list[dict[str, Any]] | None = None,
    ) -> str:
        return json.dumps(
            {
                "ok": False,
                "error": {
                    "type": error_type,
                    "message": message,
                    "details": details or [],
                },
            },
            ensure_ascii=False,
        )
