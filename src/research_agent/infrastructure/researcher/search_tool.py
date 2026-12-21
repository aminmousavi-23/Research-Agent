"""Expose a SearchProvider through the agent's bounded tool interface."""

from pydantic import BaseModel, ConfigDict, Field

from ...application.tools import RetryableToolError, ToolCategory, ToolDispatcher
from ...domain.contracts import SearchProvider, SearchProviderError, TransientSearchError


class SearchArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)

    query: str = Field(min_length=3, max_length=300, description="A concise article search query.")
    limit: int = Field(default=5, ge=1, le=10, description="Maximum number of articles to return.")


class SearchTool:
    name = "search"
    description = "Search Wikipedia articles. Returns titles, source IDs, URLs and short excerpts."
    category = ToolCategory.SEARCH
    arguments_model = SearchArguments

    def __init__(self, provider: SearchProvider) -> None:
        self._provider = provider

    async def execute(self, arguments: SearchArguments) -> str:
        try:
            response = await self._provider.search(arguments.query, limit=arguments.limit)
        except TransientSearchError as exc:
            raise RetryableToolError(str(exc)) from exc
        except SearchProviderError as exc:
            return ToolDispatcher.error_result(error_type="search_unavailable", message=str(exc))
        return response.model_dump_json()
