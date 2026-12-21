from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class AgentStopReason(StrEnum):
    FINAL_RESPONSE = "final_response"
    MAX_ITERATIONS = "max_iterations"


class ResearchRunLimits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_iterations: int = Field(default=5, gt=0)
    max_search_calls: int = Field(default=5, gt=0)
    max_sources: int = Field(default=10, gt=0)
    max_execution_seconds: int = Field(default=120, gt=0)
