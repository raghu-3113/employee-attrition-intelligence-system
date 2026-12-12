"""Historical workforce outcomes. This view does not fit or query a model."""

from html import escape

import pandas as pd
import streamlit as st

from attrition import charts
from attrition.analytics import breakdown, summary_csv
from attrition.ui import cards, chart, download, heading, panel


def comparison(summary: pd.DataFrame) -> None:
    """Keep a common 0–100% axis within a chart, with exact counts beside each label."""
    rows = []
    for label, n, exits, rate in summary.sort_values("Rate", ascending=False).itertuples():
        rows.append(f"""<div class="mini-row">
        <div class="name">{escape(str(label))}<small>{exits:,} of {n:,} left</small></div>
        <strong>{rate:.1%}</strong><div class="track"><span style="width:{rate:.3%}"></span></div></div>""")
    st.html('<div class="mini">' + "".join(rows) + "</div>")


def overview(frame: pd.DataFrame, all_rows: pd.DataFrame) -> None:
    n = len(frame)
    left = int(frame.Attrition.sum())
    retained = n - left
    overall = all_rows.Attrition.mean()
    rate = left / n
    with st.container(
        horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"
    ):
        with st.container(width="content"):
            heading(
                "Workforce overview",
                f"Showing {n:,} of {len(all_rows):,} records."
                if n != len(all_rows)
                else "Explore retention and departures across the full sample.",
            )
        download("Export summary", summary_csv(frame), "cohort-summary.csv")
    cards(
        [
            (
                "Employees",
                f"{n:,}",
                f"{frame.Department.nunique()} departments"
                if frame.Department.nunique() != 1
                else "1 department",
                "people",
            ),
            ("Departures", f"{left:,}", f"{retained:,} stayed", "exit"),
            (
                "Attrition rate",
                f"{rate:.1%}",
                f"{(rate - overall) * 100:+.1f} pp vs full sample"
                if n != len(all_rows)
                else "Full sample baseline",
                "percent",
            ),
            (
                "Avg. monthly income",
                f"{frame.MonthlyIncome.mean():,.0f}",
                f"Median {frame.MonthlyIncome.median():,.0f}",
                "wallet",
            ),
        ]
    )
    if n < 30:
        st.warning(
            "This group has fewer than 30 rows. A single departure can change its rate substantially."
        )
    first, second = st.columns([1.65, 1])
    with first, st.container(key="panel_breakdown", gap="xsmall"):
        choices = {
            "Tenure": "Tenure",
            "Job satisfaction": "JobSatisfaction",
            "Work-life balance": "WorkLifeBalance",
        }
        with st.container(
            horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
        ):
            with st.container(width="content"):
                panel(
                    "Attrition by group",
                    f"Dotted line shows the full sample rate of {overall:.1%}.",
                )
            dimension = st.selectbox(
                "Group attrition by", list(choices), label_visibility="collapsed", width=174
            )
        summary = breakdown(frame, choices[dimension])
        description = ", ".join(f"{k} at {v:.1%}" for k, v in summary.Rate.items())
        chart(charts.rates(summary, overall), f"Attrition by {dimension}. {description}")
        st.caption(
            "Years at company"
            if dimension == "Tenure"
            else f"{dimension} rating · 1 lowest, 4 highest"
        )
    with second, st.container(key="panel_outcome", gap="xsmall"):
        panel("Retention split", "Observed outcomes in this cohort")
        chart(charts.outcomes(retained, left), f"{retained} stayed, {left} left.")
        st.html(f"""<div class="outcome-key">
        <span><i style="--mark:{charts.TEAL}"></i>Stayed <b>{retained:,}</b></span>
        <span><i style="--mark:{charts.CORAL}"></i>Left <b>{left:,}</b></span></div>""")
    a, b = st.columns(2)
    with a, st.container(key="panel_dept"):
        panel("Departments", "Share of employees who left each department")
        comparison(breakdown(frame, "Department"))
    with b, st.container(key="panel_ot"):
        panel("Overtime", "Share of employees who left by schedule")
        hours = breakdown(frame, "OverTime")
        comparison(hours)
        if len(hours) == 2:
            gap = hours.at["Overtime", "Rate"] - hours.at["No overtime", "Rate"]
            st.html(
                f'<div class="insight">Overtime group difference &nbsp; <b>{gap * 100:+.1f} percentage points</b></div>'
            )
        else:
            st.caption("Select all schedules to compare overtime groups.")
    with st.expander("Retention questions to investigate", icon=":material/lightbulb:"):
        st.write(
            "Check staffing and shift coverage where overtime is common. Compare roles and tenure before attributing a gap to workload."
        )
        st.write(
            "Use voluntary feedback to understand satisfaction and career progression. Track a team-level pilot over time before drawing conclusions."
        )
        st.caption(
            "Counts describe a single sample. They cannot establish causality or an annual attrition rate. Income is shown in the source units."
        )
