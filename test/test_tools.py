import json
import unittest
from pydantic import BaseModel, ConfigDict, Field
from research_agent.application.tools import ToolCategory, ToolDispatcher
from research_agent.domain.llm import ToolCall


# region Test Models

class SearchArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=3)


# endregion


# region Fake Tool

class FakeSearchTool:
    name = "search_web"
    description = "Search the web using a query."
    category = ToolCategory.SEARCH
    arguments_model = SearchArguments

    def __init__(self) -> None:
        self.executed_arguments: SearchArguments | None = None

    async def execute(
            self,
            arguments: SearchArguments,
    ) -> str:
        self.executed_arguments = arguments
        return f"Search completed for: {arguments.query}"


# endregion


# region Tool Dispatcher Tests

class TestToolDispatcher(unittest.IsolatedAsyncioTestCase):

    def setUp(self) -> None:
        self.search_tool = FakeSearchTool()
        self.dispatcher = ToolDispatcher(
            tools=[self.search_tool]
        )

    async def test_valid_tool_execution(self) -> None:
        tool_call = ToolCall(
            id="call_001",
            name="search_web",
            arguments={"query": "Agentic AI"},
        )

        result = await self.dispatcher.execute(tool_call)

        self.assertEqual(
            result,
            "Search completed for: Agentic AI",
        )

        self.assertEqual(
            self.search_tool.executed_arguments,
            SearchArguments(query="Agentic AI"),
        )

    async def test_unknown_tool_returns_error(self) -> None:
        tool_call = ToolCall(
            id="call_002",
            name="unknown_tool",
            arguments={},
        )

        result = await self.dispatcher.execute(tool_call)
        payload = json.loads(result)

        self.assertFalse(payload["ok"])
        self.assertEqual(
            payload["error"]["type"],
            "unknown_tool",
        )

    async def test_invalid_arguments_returns_error(self) -> None:
        tool_call = ToolCall(
            id="call_003",
            name="search_web",
            arguments={},
        )

        result = await self.dispatcher.execute(tool_call)
        payload = json.loads(result)

        self.assertFalse(payload["ok"])
        self.assertEqual(
            payload["error"]["type"],
            "invalid_arguments",
        )

        self.assertIsNone(
            self.search_tool.executed_arguments
        )

    async def test_extra_arguments_are_rejected(self) -> None:
        tool_call = ToolCall(
            id="call_004",
            name="search_web",
            arguments={
                "query": "Agentic AI",
                "unexpected": "value",
            },
        )

        result = await self.dispatcher.execute(tool_call)
        payload = json.loads(result)

        self.assertFalse(payload["ok"])
        self.assertEqual(
            payload["error"]["type"],
            "invalid_arguments",
        )

    async def test_tool_definitions(self) -> None:
        definitions = self.dispatcher.definitions

        self.assertEqual(len(definitions), 1)

        definition = definitions[0]

        self.assertEqual(definition.name, "search_web")
        self.assertTrue(self.dispatcher.is_search_tool("search_web"))
        self.assertFalse(self.dispatcher.is_search_tool("unknown_tool"))
        self.assertEqual(
            definition.description,
            "Search the web using a query.",
        )

        self.assertIn(
            "query",
            definition.parameters["properties"],
        )

    async def test_duplicate_tool_names_are_rejected(self) -> None:
        another_search_tool = FakeSearchTool()

        with self.assertRaises(ValueError):
            ToolDispatcher(
                tools=[
                    self.search_tool,
                    another_search_tool,
                ]
            )


# endregion


if __name__ == "__main__":
    unittest.main()
