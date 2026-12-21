"""Opt-in live research against the provider selected in .env or the environment."""

import os
from time import monotonic
from unittest import IsolatedAsyncioTestCase, skipUnless

from research_agent.config import Settings
from research_agent.domain.models import ResearchRequest, ResearchStatus
from research_agent.main import _run_research


@skipUnless(os.getenv("RUN_RESEARCH_LIVE") == "1", "set RUN_RESEARCH_LIVE=1 for real model and search")
class LiveResearchTests(IsolatedAsyncioTestCase):
    async def test_research_with_live_model_and_search(self) -> None:
        settings = Settings.load()
        for question, wiki_language, report_language in (
            ("How do rain gardens reduce stormwater runoff?", "en", "English"),
            ("چرخهٔ آب چیست و تبخیر چه نقشی در آن دارد؟", "fa", "Persian"),
        ):
            with self.subTest(question=question, provider=settings.provider):
                start = monotonic()
                report = await _run_research(
                    settings, ResearchRequest(question=question, preferred_language=report_language),
                    wiki_language=wiki_language,
                )
                print(f"{wiki_language}: {monotonic() - start:.1f}s, "
                      f"{report.status.value}, {len(report.sources)} sources")
                self.assertEqual(report.status, ResearchStatus.COMPLETED, report.limitations)
                self.assertTrue(report.sources)
                self.assertTrue(report.findings)
                source_ids = {source.source_id for source in report.sources}
                for source in report.sources:
                    self.assertEqual(source.url.host, f"{wiki_language}.wikipedia.org")
                    self.assertTrue(source.source_id.startswith(f"wikipedia:{wiki_language}:"))
                for finding in report.findings:
                    self.assertTrue(finding.citations)
                    self.assertTrue(all(citation.source_id in source_ids for citation in finding.citations))
