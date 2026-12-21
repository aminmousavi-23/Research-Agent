import asyncio
import json
import unittest

from research_agent.application.agent import ResearchAgent
from research_agent.application.policies import RetryPolicy
from research_agent.application.state import ResearchState
from research_agent.application.tools import RetryableToolError
from research_agent.domain.llm import ToolCall


class FakeLLMProvider:
    async def generate(self, request):
        raise AssertionError("LLM should not be called in these unit tests.")


class FakeToolDispatcher:
    definitions = []

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.execution_count = 0

    def is_search_tool(self, tool_name):
        return False

    @staticmethod
    def error_result(*, error_type, message):
        return json.dumps({
            "ok": False,
            "error": {
                "type": error_type,
                "message": message,
                "details": [],
            },
        })

    async def execute(self, tool_call):
        self.execution_count += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        if callable(outcome):
            return await outcome()
        return outcome


def create_tool_call():
    return ToolCall(
        id="call_001",
        name="lookup_record",
        arguments={"record_id": "123"},
    )


class TestToolRetryPolicy(unittest.IsolatedAsyncioTestCase):
    def create_agent(self, dispatcher, *, policy=None):
        return ResearchAgent(
            llm=FakeLLMProvider(),
            tool_dispatcher=dispatcher,
            retry_policy=policy or RetryPolicy(
                max_retries=2,
                initial_delay_seconds=0,
                backoff_multiplier=2,
                max_delay_seconds=1,
                tool_timeout_seconds=1,
            ),
        )

    def create_state(self) -> ResearchState:
        return {
            "tool_attempt_count": 0,
            "tool_retry_count": 0,
        }

    async def test_retries_transient_failure_then_succeeds(self):
        dispatcher = FakeToolDispatcher([
            RetryableToolError("Temporary upstream failure"),
            "success",
        ])
        agent = self.create_agent(dispatcher)
        state = self.create_state()

        result = await agent._execute_with_retry(create_tool_call(), state)

        self.assertEqual(result, "success")
        self.assertEqual(dispatcher.execution_count, 2)
        self.assertEqual(state["tool_attempt_count"], 2)
        self.assertEqual(state["tool_retry_count"], 1)

    async def test_returns_structured_error_after_retry_exhaustion(self):
        dispatcher = FakeToolDispatcher([
            RetryableToolError("Temporary failure"),
            RetryableToolError("Temporary failure"),
            RetryableToolError("Temporary failure"),
        ])
        agent = self.create_agent(dispatcher)
        state = self.create_state()

        result = await agent._execute_with_retry(create_tool_call(), state)
        payload = json.loads(result)

        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"]["type"], "tool_retry_exhausted")
        self.assertEqual(dispatcher.execution_count, 3)
        self.assertEqual(state["tool_attempt_count"], 3)
        self.assertEqual(state["tool_retry_count"], 2)

    async def test_retries_timeout(self):
        async def slow_call():
            await asyncio.sleep(0.05)
            return "late"

        dispatcher = FakeToolDispatcher([
            slow_call,
            "success",
        ])
        agent = self.create_agent(
            dispatcher,
            policy=RetryPolicy(
                max_retries=1,
                initial_delay_seconds=0,
                tool_timeout_seconds=0.005,
            ),
        )
        state = self.create_state()

        result = await agent._execute_with_retry(create_tool_call(), state)

        self.assertEqual(result, "success")
        self.assertEqual(dispatcher.execution_count, 2)
        self.assertEqual(state["tool_retry_count"], 1)

    async def test_does_not_retry_non_retryable_exception(self):
        dispatcher = FakeToolDispatcher([ValueError("Invalid tool state")])
        agent = self.create_agent(dispatcher)
        state = self.create_state()

        with self.assertRaises(ValueError):
            await agent._execute_with_retry(create_tool_call(), state)

        self.assertEqual(dispatcher.execution_count, 1)
        self.assertEqual(state["tool_retry_count"], 0)

    async def test_structured_validation_error_is_not_retried(self):
        dispatcher = FakeToolDispatcher([
            json.dumps({
                "ok": False,
                "error": {
                    "type": "invalid_arguments",
                    "message": "Arguments failed validation.",
                    "details": [],
                },
            }),
        ])
        agent = self.create_agent(dispatcher)
        state = self.create_state()

        result = await agent._execute_with_retry(create_tool_call(), state)
        payload = json.loads(result)

        self.assertEqual(payload["error"]["type"], "invalid_arguments")
        self.assertEqual(dispatcher.execution_count, 1)
        self.assertEqual(state["tool_retry_count"], 0)

    async def test_zero_retries_allows_one_attempt(self):
        dispatcher = FakeToolDispatcher([
            RetryableToolError("Temporary failure"),
        ])
        agent = self.create_agent(
            dispatcher,
            policy=RetryPolicy(max_retries=0, initial_delay_seconds=0),
        )
        state = self.create_state()

        result = await agent._execute_with_retry(create_tool_call(), state)
        payload = json.loads(result)

        self.assertEqual(payload["error"]["type"], "tool_retry_exhausted")
        self.assertEqual(dispatcher.execution_count, 1)
        self.assertEqual(state["tool_retry_count"], 0)


if __name__ == "__main__":
    unittest.main()
