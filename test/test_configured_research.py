"""Offline CLI-to-HTTP-to-report validation for either configured provider."""

import io
import json
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import httpx

from research_agent.config import Settings
from research_agent.domain.models import SearchResponse
from research_agent.main import main
from test.test_integration import answer


class ConfiguredResearchTests(TestCase):
    def test_both_providers_search_and_return_a_cited_report(self) -> None:
        for local in (True, False):
            with self.subTest(local=local), TemporaryDirectory() as directory:
                events = []
                config = Path(directory) / ".env"
                config.write_text(
                    f"LLM_PROVIDER={'local' if local else 'openai_compatible'}\n"
                    "LLM_MODEL=test-model\nOPENAI_BASE_URL=https://llm.example/custom/v1/\n"
                    "OPENAI_API_KEY=offline-test-token\n", encoding="utf-8",
                )
                output = io.StringIO()

                def llm(req: httpx.Request) -> httpx.Response:
                    if local:
                        self.assertEqual(req.url.path, "/api/chat")
                        self.assertNotIn("Authorization", req.headers)
                    else:
                        self.assertEqual(req.url.path, "/custom/v1/chat/completions")
                        self.assertEqual(req.headers["Authorization"], "Bearer offline-test-token")
                    body = json.loads(req.content)
                    self.assertEqual(body["model"], "test-model")
                    self.assertIs(body["stream"], False)
                    self.assertEqual(body["tools"][0]["function"]["name"], "search")
                    message = {"role": "assistant"}
                    if not events:
                        events.append("llm")
                        args = {"query": "rain garden", "limit": 1}
                        call = {"function": {"name": "search", "arguments": args}}
                        if not local:
                            call.update(id="call-1", type="function")
                            call["function"]["arguments"] = json.dumps(args)
                        message["tool_calls"] = [call]
                    else:
                        self.assertEqual(events, ["llm", "search"])
                        events.append("llm")
                        prior, tool = body["messages"][-2:]
                        self.assertEqual(tool["role"], "tool")
                        if local:
                            self.assertEqual(tool["tool_name"], "search")
                        else:
                            call = prior["tool_calls"][0]
                            self.assertEqual(tool["tool_call_id"], call["id"])
                            self.assertEqual(json.loads(call["function"]["arguments"])["limit"], 1)
                        source = SearchResponse.model_validate_json(tool["content"]).results[0]
                        message["content"] = answer(source).content
                    result = {"done": True, "message": message} if local else {"choices": [{"message": message}]}
                    return httpx.Response(200, json=result)

                def wiki(req: httpx.Request) -> httpx.Response:
                    self.assertEqual(req.url.host, "en.wikipedia.org")
                    self.assertNotIn("Authorization", req.headers)
                    events.append("search")
                    return httpx.Response(200, json={"query": {"search": [
                        {"pageid": 42, "title": "Rain garden", "snippet": "Reduces runoff."},
                    ]}})

                def dispatch(req: httpx.Request) -> httpx.Response:
                    return wiki(req) if req.url.host == "en.wikipedia.org" else llm(req)

                async_client = httpx.AsyncClient
                with (
                    patch.dict(os.environ, {}, clear=True),
                    patch.object(httpx, "AsyncClient", side_effect=lambda **kwargs: async_client(
                        transport=httpx.MockTransport(dispatch), **kwargs,
                    )),
                    redirect_stdout(output),
                ):
                    self.assertEqual(main(["--env-file", str(config), "How do rain gardens reduce runoff?"]), 0)
                report = json.loads(output.getvalue())
                self.assertEqual(events, ["llm", "search", "llm"])
                self.assertEqual(report["status"], "completed")
                self.assertEqual(report["findings"][0]["citations"][0]["source_id"], "wikipedia:en:42")
                self.assertEqual(report["sources"][0]["source_id"], "wikipedia:en:42")
                self.assertNotIn("offline-test-token", output.getvalue())

    def test_precedence_and_secret_redaction(self) -> None:
        with TemporaryDirectory() as directory:
            config = Path(directory) / ".env"
            config.write_text(
                "LLM_PROVIDER=openai_compatible\nLLM_MODEL=file-model\nOPENAI_API_KEY=file-key\n",
                encoding="utf-8",
            )
            settings = Settings.load(config, environ={"LLM_MODEL": "process-model", "OPENAI_API_KEY": "process-key"})
            self.assertEqual(settings.model, "process-model")
            self.assertEqual(settings.api_key.get_secret_value(), "process-key")
            self.assertNotIn("process-key", repr(settings))
            self.assertEqual(Settings.load(config, environ={}, model_override="cli-model").model, "cli-model")

    def test_dotenv_is_loaded_from_current_directory_by_default(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".env").write_text("LLM_PROVIDER=local\nLLM_MODEL=custom-local\n", encoding="utf-8")
            with patch("research_agent.config.Path.cwd", return_value=root):
                self.assertEqual(Settings.load(environ={}).model, "custom-local")
            with self.assertRaisesRegex(ValueError, "--env-file does not exist"):
                Settings.load(root / ".env.missing", environ={})

    def test_missing_key_stops_before_research(self) -> None:
        with TemporaryDirectory() as directory:
            config = Path(directory) / ".env"
            config.write_text("LLM_PROVIDER=openai_compatible\nLLM_MODEL=test-model\n", encoding="utf-8")
            error = io.StringIO()
            with patch.dict(os.environ, {}, clear=True), redirect_stderr(error), patch("research_agent.main._run_research") as run:
                self.assertEqual(main(["--env-file", str(config), "How do rain gardens work?"]), 1)
                run.assert_not_called()
            self.assertIn("Set OPENAI_API_KEY", error.getvalue())
