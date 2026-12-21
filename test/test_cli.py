"""Offline checks of CLI model selection and report output."""

import io
import json
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import AsyncMock, patch

from research_agent.domain.models import ResearchReport
from research_agent.infrastructure.llm.ollama import OllamaConnectionError
from research_agent.main import main


class ResearchCLITests(TestCase):
    def test_defaults_to_llama_3b_and_prints_json(self) -> None:
        report = ResearchReport.model_validate({
            "status": "incomplete", "summary": "No evidence", "findings": [], "sources": [],
            "uncertainty": {"status": "missing", "decision": "abstain", "rationale": "No results"},
        })
        output = io.StringIO()
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, {}, clear=True),
            patch("research_agent.main._run_research", AsyncMock(return_value=report)) as run,
            redirect_stdout(output),
        ):
            config = Path(directory) / "empty.env"
            config.touch()
            self.assertEqual(main(["--env-file", str(config), "How do rain gardens work?"]), 0)
        settings, request = run.await_args.args
        self.assertEqual(settings.provider, "local")
        self.assertEqual(settings.model, "llama3.2:3b")
        self.assertEqual(settings.base_url, "http://127.0.0.1:11434")
        self.assertEqual(run.await_args.kwargs["wiki_language"], "en")
        self.assertEqual(request.question, "How do rain gardens work?")
        self.assertEqual(json.loads(output.getvalue())["status"], "incomplete")

    def test_ollama_failure_returns_nonzero_and_explains_error(self) -> None:
        error = io.StringIO()
        with (
            patch("research_agent.main.Settings.load"),
            patch("research_agent.main._run_research", AsyncMock(side_effect=OllamaConnectionError("No server"))),
            redirect_stderr(error),
        ):
            self.assertEqual(main(["How do rain gardens work?"]), 1)
        self.assertIn("Research failed: No server", error.getvalue())
