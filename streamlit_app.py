"""Streamlit entry point for Employee Attrition Intelligence System."""

import logging

import pandas as pd
import streamlit as st

from attrition.data import ROOT, fingerprint, load_data
from attrition.explorer import explorer, review
from attrition.overview import overview
from attrition.ui import sidebar

st.set_page_config(
    page_title="Employee Attrition Intelligence System",
    page_icon=str(ROOT / "attrition" / "mark.svg"),
    layout="wide",
)
logger = logging.getLogger(__name__)


@st.cache_data(max_entries=1, show_spinner="Validating sample records…")
def snapshot(digest: str) -> pd.DataFrame:
    """Invalidate the cached data when the checked-in snapshot changes."""
    return load_data()


def main() -> None:
    st.html(ROOT / "attrition" / "style.css")
    data = snapshot(fingerprint())
    pages = [
        st.Page(
            lambda: overview(selected, data),
            title="Overview",
            icon=":material/grid_view:",
            default=True,
        ),
        st.Page(
            lambda: explorer(selected, data),
            title="Risk explorer",
            url_path="risk",
            icon=":material/person_search:",
        ),
        st.Page(
            lambda: review(data),
            title="Model evaluation",
            url_path="evaluation",
            icon=":material/query_stats:",
        ),
    ]
    page = st.navigation(pages, position="hidden")
    show_filters = page.url_path != "evaluation"
    selected = sidebar(data, pages, page.url_path)
    if show_filters and selected.empty:
        st.info("No records match this cohort. Change a filter or choose Reset filters.")
        return
    page.run()


try:
    main()
except (OSError, ValueError, KeyError, pd.errors.ParserError):
    logger.exception("Failed to load or analyze the bundled snapshot.")
    st.error(
        "The sample or model report could not be processed. Check the repository data and run the evaluation command."
    )
