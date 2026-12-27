"""Streamlit presentation for the bounded research agent."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from html import escape
from typing import Any

import streamlit as st
from pydantic import ValidationError

from research_agent.application.tools import RunMetrics
from research_agent.config import Settings
from research_agent.domain.models import (
    EvidenceAssessment,
    EvidenceStatus,
    ResearchReport,
    ResearchRequest,
    ResearchStatus,
    UncertaintyDecision,
)
from research_agent.domain.policies import ResearchRunLimits
from research_agent.presentation.runtime import run_research
from theme import apply_theme

EXAMPLE_QUESTIONS = [
    "How do rain gardens reduce urban stormwater runoff?",
    "What are the main differences between solar and wind power?",
    "How does CRISPR gene editing work at a high level?",
]


def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def _init_state() -> None:
    st.session_state.setdefault("active_report", None)
    st.session_state.setdefault("active_metrics", None)
    st.session_state.setdefault("active_question", "")
    st.session_state.setdefault("history", [])


def _load_settings() -> tuple[Settings | None, str | None]:
    try:
        return Settings.load(), None
    except (ValueError, OSError) as exc:
        return None, str(exc)


def _run_async(coro: Any) -> Any:
    """Run one backend coroutine from Streamlit's synchronous script."""
    return asyncio.run(coro)


def _status_label(report: ResearchReport) -> tuple[str, str]:
    decision = report.uncertainty.decision.value.replace("_", " ").title()
    if report.status.value == "completed" and decision == "Answer":
        return "Answer ready", "success"
    if decision in {"Abstain", "Ask User"}:
        return decision, "warning"
    return decision, ""


def _demo_report(question: str, reason: str) -> ResearchReport:
    """Return an explicit source-free preview when no provider is available."""
    return ResearchReport(
        status=ResearchStatus.INCOMPLETE,
        summary=(
            "This is a UI preview. Connect a configured model provider to research this "
            f"question: {question}"
        ),
        findings=[],
        sources=[],
        limitations=[f"Demo fallback used because the research provider was unavailable: {reason}"],
        uncertainty=EvidenceAssessment(
            status=EvidenceStatus.MISSING,
            decision=UncertaintyDecision.ABSTAIN,
            rationale="No live research was performed in demo fallback mode.",
        ),
    )


def _save_result(report: ResearchReport, metrics: RunMetrics, question: str) -> None:
    st.session_state.active_report = report
    st.session_state.active_metrics = metrics
    st.session_state.active_question = question


def _source_link(source: Any, label: str) -> str:
    return f'<a href="{escape(str(source.url))}" target="_blank">{escape(label)}</a>'


def _render_report(report: ResearchReport) -> None:
    answer_col, source_col = st.columns([3, 1], gap="large")
    source_map = {source.source_id: source for source in report.sources}

    with answer_col:
        st.markdown("### Answer")
        label, style = _status_label(report)
        if style != "success":
            st.warning("The evidence is incomplete, so treat this answer with caution.")
        _html(f'<div class="card">{escape(report.summary)}</div>')
        for finding in report.findings:
            links = " ".join(
                _source_link(source_map[c.source_id], f"[{c.source_id}]")
                for c in finding.citations
                if c.source_id in source_map
            )
            _html(f'<div class="finding">{escape(finding.statement)} {links}</div>')

    with source_col:
        if report.sources:
            st.markdown("### Sources")
            for source in report.sources:
                _html(
                    f'<a class="source-link" href="{escape(str(source.url))}" target="_blank">'
                    f'<span class="source-id">{escape(str(source.source_id))}</span> '
                    f'<span class="source-title">{escape(source.title)}</span></a>'
                )


def _render_sidebar(settings: Settings | None, settings_error: str | None) -> dict[str, Any]:
    with st.sidebar:
        _html(
            '<div class="brand"><div class="brand-mark">R</div>'
            "<div>Research Agent</div></div>"
        )
        st.caption("Bounded, source-aware research")
        st.divider()
        st.markdown("#### Workspace")
        if settings_error:
            st.error("Configuration needs attention")
            st.caption(settings_error)
        elif settings:
            st.success(f"{settings.provider.replace('_', ' ').title()} provider ready")
            st.caption(f"Model · {settings.model}")

        wiki_language = st.text_input(
            "Wikipedia edition",
            value=settings.wikipedia_language if settings else "en",
            max_chars=12,
            help="Language code such as en, fa, or de.",
        )
        model = st.text_input(
            "Model",
            value=settings.model if settings else "",
            help="Override the model from .env for this session.",
        )
        report_language = st.selectbox(
            "Report language", ["English", "Persian", "Spanish", "German"]
        )
        st.markdown("#### Run limits")
        max_iterations = st.slider("Model turns", 1, 10, 5)
        max_sources = st.slider("Unique sources", 1, 20, 10)
        timeout_seconds = st.slider("Timeout (seconds)", 30, 240, 120, step=10)
        with st.expander("How this works"):
            st.caption(
                "The agent searches one Wikipedia edition, checks evidence against a structured "
                "report schema, and shows uncertainty when the evidence is incomplete."
            )
        demo_fallback = st.toggle(
            "Demo preview if provider fails",
            value=True,
            help="Shows the report layout with an incomplete state when no model is available.",
        )

    return {
        "wiki_language": wiki_language.strip().lower(),
        "model": model.strip(),
        "report_language": report_language,
        "limits": ResearchRunLimits(
            max_iterations=max_iterations,
            max_sources=max_sources,
            max_search_calls=max_iterations,
            max_execution_seconds=timeout_seconds,
        ),
        "demo_fallback": demo_fallback,
    }


def _handle_submit(
    question: str,
    settings: Settings | None,
    settings_error: str | None,
    sidebar: dict[str, Any],
) -> None:
    if len(question) < 5:
        st.warning("Enter a research question with at least five characters.")
        return

    if settings is None:
        if sidebar["demo_fallback"]:
            report = _demo_report(question, settings_error or "invalid configuration")
            _save_result(report, RunMetrics(stop_reason="demo_fallback"), question)
            st.warning("Provider configuration is unavailable, so this is a demo preview.")
        else:
            st.error("Configure the provider in .env before starting a research run.")
        return

    metrics = RunMetrics()
    with st.status("Researching your question…", expanded=True) as status:
        st.write("Searching Wikipedia and checking evidence…")
        try:
            request = ResearchRequest(
                question=question,
                preferred_language=sidebar["report_language"],
            )
            run_settings = settings.model_copy(
                update={
                    "wikipedia_language": sidebar["wiki_language"] or settings.wikipedia_language,
                    "model": sidebar["model"] or settings.model,
                }
            )
            report, metrics = _run_async(
                run_research(run_settings, request, limits=sidebar["limits"], metrics=metrics)
            )
        except ValidationError as exc:
            status.update(label="Question could not be validated", state="error")
            st.error(str(exc))
        except Exception as exc:
            status.update(label="Research run failed", state="error")
            if sidebar["demo_fallback"]:
                metrics.stop_reason = "demo_fallback"
                _save_result(_demo_report(question, type(exc).__name__), metrics, question)
                st.warning("The provider is unavailable, so this is a demo preview.")
            else:
                st.error(f"{type(exc).__name__}: {exc}")
        else:
            status.update(label="Research complete", state="complete", expanded=False)
            _save_result(report, metrics, question)
            entry = {
                "question": question,
                "timestamp": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            }
            st.session_state.history = [entry, *st.session_state.history][:5]


def _render_empty_state() -> None:
    st.markdown("### Start with a focused question")
    cards = [
        ("Search with guardrails", "Explicit limits on turns, searches, sources, and time."),
        ("See the evidence", "Every finding links back to accepted Wikipedia sources."),
        ("Understand uncertainty", "Partial, conflicting, or missing evidence is explained."),
    ]
    for column, (title, body) in zip(st.columns(3), cards, strict=True):
        with column:
            _html(f'<div class="card"><h3>{title}</h3><div class="small-muted">{body}</div></div>')


def main() -> None:
    st.set_page_config(
        page_title="Research Agent",
        page_icon="✦",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_state()
    apply_theme()
    settings, settings_error = _load_settings()
    sidebar = _render_sidebar(settings, settings_error)

    _html(
        '<div class="hero"><div class="eyebrow">Evidence-aware research workspace</div>'
        "<h1>Ask a question.<br>Get a grounded answer.</h1>"
        "<p>Research Agent combines bounded retrieval, structured findings, and explicit "
        "uncertainty so you can see what the evidence supports.</p></div>"
    )

    with st.form("research_form"):
        question = st.text_area(
            "What would you like to research?",
            value=st.session_state.active_question,
            placeholder="Example: How do rain gardens reduce urban stormwater runoff?",
            height=110,
        )
        submitted = st.form_submit_button(
            "✦  Research this question", type="primary", width="stretch"
        )

    st.caption("Try one of these")
    for column, example in zip(st.columns(3), EXAMPLE_QUESTIONS, strict=True):
        with column:
            if st.button(example, key=f"example_{example}", width="stretch"):
                st.session_state.active_question = example
                st.rerun()

    if submitted:
        _handle_submit(question.strip(), settings, settings_error, sidebar)

    report = st.session_state.active_report
    if report is not None:
        st.divider()
        _render_report(report)
    else:
        _render_empty_state()

    if st.session_state.history:
        with st.sidebar:
            st.divider()
            st.markdown("#### Recent questions")
            for item in st.session_state.history:
                st.caption(f"{item['timestamp']} · {item['question']}")


if __name__ == "__main__":
    main()