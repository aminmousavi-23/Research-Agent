import math
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StopReason(StrEnum):
    FINAL_RESPONSE = "final_response"
    QUALIFIED_RESPONSE = "qualified_response"
    CLARIFICATION_REQUIRED = "clarification_required"
    ABSTAINED = "abstained"
    RETRIEVAL_BUDGET_EXHAUSTED = "retrieval_budget_exhausted"
    RETRIEVAL_UNAVAILABLE = "retrieval_unavailable"
    MAX_ITERATIONS = "max_iterations"
    CORRECTION_EXHAUSTED = "correction_exhausted"
    TIMEOUT = "timeout"


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ResearchRunLimits(Policy):
    max_iterations: int = Field(default=5, gt=0)
    max_search_calls: int = Field(default=5, gt=0)
    max_sources: int = Field(default=10, gt=0)
    max_execution_seconds: float = Field(default=120, gt=0)

    @field_validator("max_execution_seconds")
    @classmethod
    def finite_deadline(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("max_execution_seconds must be finite.")
        return value


class RetryPolicy(Policy):
    max_retries: int = Field(default=2, ge=0)
    initial_delay_seconds: float = Field(default=0.5, ge=0)
    backoff_multiplier: float = Field(default=2, ge=1)
    max_delay_seconds: float = Field(default=5, gt=0)
    tool_timeout_seconds: float = Field(default=15, gt=0)

    @field_validator(
        "initial_delay_seconds",
        "backoff_multiplier",
        "max_delay_seconds",
        "tool_timeout_seconds",
    )
    @classmethod
    def finite_retry_values(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Retry policy values must be finite.")
        return value


class UncertaintyPolicy(Policy):
    max_retrieval_rounds: int = Field(default=2, ge=0)
    max_suggested_queries: int = Field(default=3, gt=0)


class SelfCorrectionPolicy(Policy):
    max_attempts: int = Field(default=2, ge=0)
