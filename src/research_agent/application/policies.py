from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class AgentStopReason(StrEnum):
    FINAL_RESPONSE = "final_response"
    MAX_ITERATIONS = "max_iterations"
    CORRECTION_EXHAUSTED = "correction_exhausted"


class ResearchRunLimits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_iterations: int = Field(default=5, gt=0)
    max_search_calls: int = Field(default=5, gt=0)
    max_sources: int = Field(default=10, gt=0)
    max_execution_seconds: int = Field(default=120, gt=0)


class RetryPolicy(BaseModel):
    """Controls retries for transient tool execution failures."""

    model_config = ConfigDict(extra="forbid")

    max_retries: int = Field(default=2, ge=0)
    initial_delay_seconds: float = Field(default=0.5, ge=0)
    backoff_multiplier: float = Field(default=2.0, ge=1)
    max_delay_seconds: float = Field(default=5.0, gt=0)
    tool_timeout_seconds: float = Field(default=15.0, gt=0)


class SelfCorrectionPolicy(BaseModel):
    """Bounds attempts to repair an invalid final model response."""

    model_config = ConfigDict(extra="forbid")

    max_attempts: int = Field(default=2, ge=0)
