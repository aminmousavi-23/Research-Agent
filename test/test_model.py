from pydantic import ValidationError

from research_agent.application.policies import ResearchRunLimits
from research_agent.domain.models import ResearchRequest


# region Validations

limits = ResearchRunLimits()
assert limits.max_iterations == 5

try:
    ResearchRunLimits(max_iterations=0)
except ValidationError:
    print("Zero iteration limit rejected.")

try:
    ResearchRunLimits(max_iterations=-1)
except ValidationError:
    print("Negative iteration limit rejected.")

try:
    ResearchRequest(
        question="What is RAG?",
    )
except ValidationError:
    print("Unexpected field rejected.")

# endregion