from enum import StrEnum
from typing import Any

from pydantic import Field, model_validator

from .models import DomainModel


# region Enums

class LLMRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


# endregion


# region Tool Models

class ToolCall(DomainModel):
    """A tool execution request returned by the LLM."""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, Any]


class ToolDefinition(DomainModel):
    """A tool schema exposed to the LLM."""

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    parameters: dict[str, Any]


# endregion


# region Message Models

class LLMMessage(DomainModel):
    """A normalized conversation message."""

    role: LLMRole
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None

    @model_validator(mode="after")
    def validate_message(self) -> "LLMMessage":

        if self.role == LLMRole.TOOL:

            if not self.tool_call_id:
                raise ValueError(
                    "Tool messages require a tool_call_id."
                )

            if not self.tool_name:
                raise ValueError(
                    "Tool messages require a tool_name."
                )

            if self.tool_calls:
                raise ValueError(
                    "Tool messages cannot contain tool_calls."
                )

            if self.content is None:
                raise ValueError(
                    "Tool messages require content."
                )

        else:

            if self.tool_call_id is not None:
                raise ValueError(
                    "Only tool messages can contain tool_call_id."
                )

            if self.tool_name is not None:
                raise ValueError(
                    "Only tool messages can contain tool_name."
                )

            if self.role != LLMRole.ASSISTANT and self.tool_calls:
                raise ValueError(
                    "Only assistant messages can contain tool_calls."
                )

            if self.content is None and not self.tool_calls:
                raise ValueError(
                    "A message must contain content or tool_calls."
                )

        return self
        return self


# endregion


# region Request and Response Models

class LLMRequest(DomainModel):
    """Input passed from the application to an LLM provider."""

    messages: list[LLMMessage] = Field(min_length=1)
    tools: list[ToolDefinition] = Field(default_factory=list)


class LLMResponse(DomainModel):
    """Normalized response returned by an LLM provider."""

    message: LLMMessage

    @model_validator(mode="after")
    def validate_response(self) -> "LLMResponse":
        if self.message.role != LLMRole.ASSISTANT:
            raise ValueError("LLM response must contain an assistant message.")
        return self

# endregion
