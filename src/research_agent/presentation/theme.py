"""Light and dark styles for the Research Agent UI."""

import streamlit as st

PALETTES = {
    "dark": {
        "surface": "#171326", "raised": "#211a38", "ink": "#f4f1fa",
        "muted": "#b0a8c8", "line": "#332b52", "accent": "#b79cff",
        "soft": "#2a2050", "success": "#5eead4", "success-soft": "#10332f",
        "warning": "#fbbf24", "warning-soft": "#3a2a0c",
        "hero": "linear-gradient(135deg, #2b1a5c 0%, #171326 60%, #122a35 100%)",
    },
    "light": {
        "surface": "#ffffff", "raised": "#f1f1f8", "ink": "#1b1a2e",
        "muted": "#57556f", "line": "#dddce8", "accent": "#4f46e5",
        "soft": "#ecebfd", "success": "#0f766e", "success-soft": "#dcf5f1",
        "warning": "#92500a", "warning-soft": "#fdf0d5",
        "hero": "linear-gradient(135deg, #e9e7ff 0%, #f4f6ff 60%, #e3f6f4 100%)",
    },
}

CSS = """
.hero { padding: 2rem; border: 1px solid var(--line); border-radius: 1.2rem;
        background: var(--hero); margin-bottom: 1rem; }
.hero h1 { color: var(--ink); margin: .3rem 0; }
.hero p { color: var(--muted); max-width: 46rem; margin: 0; }
.eyebrow, .source-id, .finding-index { color: var(--accent); font-weight: 700; }
.brand { display: flex; align-items: center; gap: .7rem; font-weight: 700; }
.brand-mark { display: grid; place-items: center; width: 2.3rem; height: 2.3rem;
    border-radius: .7rem; color: #fff;
    background: linear-gradient(135deg, #4f46e5, #7c3aed); }
.card, .source-link { background: var(--surface); border: 1px solid var(--line);
    border-radius: .9rem; padding: 1rem 1.2rem; color: var(--ink); }
.card { white-space: pre-wrap; height: 100%; }
.card h3 { color: var(--ink); white-space: normal; }
.status-pill { display: inline-block; padding: .3rem .75rem; border-radius: 999px;
    background: var(--soft); color: var(--accent); font-weight: 700; font-size: .8rem; }
.status-pill.success { background: var(--success-soft); color: var(--success); }
.status-pill.warning { background: var(--warning-soft); color: var(--warning); }
.finding { padding: 1rem 0; border-bottom: 1px solid var(--line); color: var(--ink); }
.finding-index { margin-right: .75rem; }
a.source-link { display: block; margin-bottom: .6rem; text-decoration: none !important; }
a.source-link:hover { border-color: var(--accent); background: var(--raised); }
.source-title { color: var(--ink); }
.source-url, .small-muted { color: var(--muted); font-size: .85rem;
    overflow-wrap: anywhere; }
"""


def apply_theme() -> None:
    """Inject CSS that matches Streamlit's active light or dark theme."""
    mode = "light" if st.context.theme.type == "light" else "dark"
    tokens = "".join(f"--{k}: {v};" for k, v in PALETTES[mode].items())
    st.markdown(f"<style>:root {{{tokens}}}{CSS}</style>", unsafe_allow_html=True)
