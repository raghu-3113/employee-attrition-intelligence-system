"""Reusable dashboard components. Only escaped text enters HTML fragments."""

from base64 import b64encode
from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from attrition.analytics import TENURE_LABELS, cohort
from attrition.data import ROOT

# Compact line icons with a shared 24x24 view box.
ICONS = {
    "chart": "M3 3v18h18 M7 16l4-7 4 3 6-8",
    "target": "M3 12a9 9 0 1 0 18 0a9 9 0 1 0-18 0 M8 12a4 4 0 1 0 8 0a4 4 0 1 0-8 0",
    "check": "M3 12l6 6L21 5",
    "people": "M15 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2 M5 7a3.5 3.5 0 1 0 7 0a3.5 3.5 0 1 0-7 0 M16 4a3.5 3.5 0 0 1 0 7 M18 15q4 1 4 6",
    "exit": "M10 3H4v18h6 M8 12h13 M16 7l5 5-5 5",
    "percent": "M4 20 20 4 M4 7a3 3 0 1 0 6 0a3 3 0 1 0-6 0 M14 17a3 3 0 1 0 6 0a3 3 0 1 0-6 0",
    "wallet": "M20 8V5H5a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h16V9H5a2 2 0 0 1-2-2 M21 13h-5v4h5",
}
COLORS = [
    ("#2065ae", "#eaf2ff"),
    ("#bf502d", "#fff0e9"),
    ("#087668", "#e4f6f0"),
    ("#6e54af", "#f1edfc"),
]


def heading(title: str, subtitle: str, section: str = "People analytics") -> None:
    st.html(f"""<div class="view-title"><div class="eyebrow">{escape(section)}</div>
    <h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>""")


def panel(title: str, subtitle: str) -> None:
    st.html(f"""<div class="panel-title" role="heading" aria-level="2">{escape(title)}</div>
    <div class="subline">{escape(subtitle)}</div>""")


def image(svg: str, size: int) -> str:
    """Embed fixed local artwork as images supported by Streamlit's HTML sanitizer."""
    encoded = b64encode(svg.encode()).decode()
    return f'<img alt="" width="{size}" height="{size}" src="data:image/svg+xml;base64,{encoded}">'


def cards(items: list[tuple[str, str, str, str]]) -> None:
    tiles = []
    for (label, value, detail, icon), (ink, tint) in zip(items, COLORS, strict=True):
        glyph = image(
            f"""<svg xmlns="http://www.w3.org/2000/svg" fill="none" stroke="{ink}"
            stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" viewBox="0 0 24 24">
            <path d="{ICONS[icon]}"/></svg>""",
            19,
        )
        tiles.append(f"""<div class="kpi"><div class="kpi-label">
        <span class="kpi-icon" style="--ink:{ink};--tint:{tint}">
        {glyph}</span>{escape(label)}</div>
        <strong>{escape(value)}</strong><small>{escape(detail)}</small></div>""")
    st.html('<div class="kpis">' + "".join(tiles) + "</div>")


def chart(fig: go.Figure, alt: str) -> None:
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        alt=alt,
        config={"displayModeBar": False, "scrollZoom": False},
    )


def download(label: str, content: bytes, filename: str) -> None:
    st.download_button(
        label,
        content,
        file_name=filename,
        mime="text/csv",
        on_click="ignore",
        icon=":material/download:",
        type="primary",
    )


def reset_filters() -> None:
    st.session_state.update(
        department="All departments", overtime="All schedules", tenure="All tenures"
    )


def sidebar(frame: pd.DataFrame, pages: list, current: str) -> pd.DataFrame:
    show_filters = current != "evaluation"
    with st.sidebar:
        logo = image((ROOT / "attrition" / "mark.svg").read_text(encoding="utf-8"), 41)
        st.html(
            f"""<div class="brand">{logo}<div><strong>Attrition</strong><small>Intelligence System</small></div></div>"""
        )
        st.html('<div class="rail-label">Workspace</div>')
        with st.container(gap="xxsmall"):
            for page in pages:
                with st.container(key="active_page" if page.url_path == current else None):
                    st.page_link(page, width="stretch")
        st.divider()
        with st.container() if show_filters else st.container(key="hidden_filters"):
            st.html('<div class="rail-label">Cohort filters</div>')
            department = st.selectbox(
                "Department",
                ["All departments", *sorted(frame.Department.unique())],
                key="department",
            )
            overtime = st.selectbox("Overtime", ["All schedules", "Yes", "No"], key="overtime")
            tenure = st.selectbox("Years at company", ["All tenures", *TENURE_LABELS], key="tenure")
            st.button(
                "Reset filters",
                icon=":material/restart_alt:",
                on_click=reset_filters,
                width="stretch",
            )
        if not show_filters:
            st.html("<style>.st-key-hidden_filters {display:none}</style>")
            st.caption("Evaluation always uses the fixed development and holdout splits.")
        st.html("""<div class="rail-note"><b>Fictional IBM HR sample</b><br>
        For education only. Do not use for employment decisions.<br>
        <a href="https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset"
           target="_blank" rel="noopener noreferrer">Source</a> ·
        <a href="https://opendatacommons.org/licenses/odbl/1-0/" target="_blank" rel="noopener noreferrer">ODbL</a> ·
        <a href="https://opendatacommons.org/licenses/dbcl/1-0/" target="_blank" rel="noopener noreferrer">DbCL</a></div>""")
    return cohort(frame, department, overtime, tenure)
