"""Plotly figures for the observed outcomes and model explanations."""

import re

import pandas as pd
import plotly.graph_objects as go

TEAL = "#138579"
CORAL = "#DB6949"
INK = "#20364B"
MUTED = "#586D81"
GRID = "#E6EDF1"


def styled(fig: go.Figure, height: int, top: int = 8) -> go.Figure:
    fig.update_layout(
        template="none",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=2, r=2, b=2, t=top),
        font=dict(family="Arial, sans-serif", size=13, color=MUTED),
        showlegend=False,
        hoverlabel=dict(bgcolor=INK, font_color="white", bordercolor=INK),
        dragmode=False,
        barcornerradius=5,
    )
    fig.update_xaxes(automargin=True, fixedrange=True, showgrid=False, zeroline=False)
    fig.update_yaxes(automargin=True, fixedrange=True, gridcolor=GRID, zeroline=False)
    return fig


def outcomes(stayed: int, left: int) -> go.Figure:
    fig = go.Figure(
        go.Pie(
            labels=["Stayed", "Left"],
            values=[stayed, left],
            hole=0.75,
            sort=False,
            direction="clockwise",
            rotation=0,
            textinfo="none",
            marker=dict(colors=[TEAL, CORAL], line=dict(color="#FFFFFF", width=3)),
            hovertemplate="%{label} · %{value:,} (%{percent:.1%})<extra></extra>",
        )
    )
    fig.add_annotation(
        x=0.5,
        y=0.55,
        text=f"<b>{stayed / (left + stayed):.1%}</b>",
        font=dict(size=28, color=INK),
        showarrow=False,
    )
    fig.add_annotation(
        x=0.5, y=0.37, text="Retained", font=dict(size=13, color=MUTED), showarrow=False
    )
    return styled(fig, 234, 2)


def rates(summary: pd.DataFrame, reference: float) -> go.Figure:
    """Show rates with the group size in hover text, never a time series."""
    labels = summary.index.astype(str).tolist()
    rates = summary.Rate.to_list()
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=rates,
            marker_color=TEAL,
            width=0.58,
            text=[f"{rate:.1%}" for rate in rates],
            textposition="outside",
            textfont=dict(color=INK, size=13),
            cliponaxis=False,
            customdata=summary[["Departures", "Employees"]].values.tolist(),
            hovertemplate="%{x} · %{y:.1%}<br>%{customdata[0]} of %{customdata[1]} left<extra></extra>",
        )
    )
    fig.add_hline(y=reference, line_dash="dot", line_color="#889BAD", line_width=1.7, layer="below")
    fig.update_yaxes(tickformat=".0%", range=[0, max(*rates, reference) * 1.23], nticks=5)
    fig.update_xaxes(type="category", tickangle=0)
    return styled(fig, 240)


def feature_label(name: str) -> str:
    special = {
        "OverTime": "Overtime",
        "YearsWithCurrManager": "Years with manager",
        "IncomeExperienceRatio": "Income / experience",
        "WorkStressFlag": "Overtime + travel",
        "TrainingTimesLastYear": "Training sessions",
        "NumCompaniesWorked": "Past employers",
    }
    return special.get(name, re.sub("([a-z])([A-Z])", r"\1 \2", name).capitalize())


def impacts(values: pd.Series, local: bool) -> go.Figure:
    chosen = values.loc[values.abs().nlargest(7).index].iloc[::-1]
    colors = [CORAL if local and v > 0 else TEAL for v in chosen]
    fig = go.Figure(
        go.Bar(
            orientation="h",
            x=chosen.tolist(),
            y=[feature_label(c) for c in chosen.index],
            marker_color=colors,
            width=0.56,
            text=[f"{v:+.2f}" if local else f"{v:.2f}" for v in chosen],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=INK, size=12),
            hovertemplate="%{y}<br>%{x:.3f} log-odds<extra></extra>",
        )
    )
    styled(fig, 298)
    span = max(abs(chosen).max(), 0.01)
    fig.update_xaxes(
        range=[-span * 1.42 if local else 0, span * 1.42],
        showticklabels=False,
        zeroline=True,
        zerolinecolor="#A3B3BE",
    )
    fig.update_yaxes(showgrid=False, tickfont_size=12, ticklabelstandoff=6)
    return fig
