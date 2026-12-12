"""Out-of-sample risk inspection, what-if analysis and benchmark diagnostics."""

import pandas as pd
import streamlit as st

from attrition import charts
from attrition.analytics import BANDS, risk_report
from attrition.data import features
from attrition.evaluate import read_report, threshold_metrics
from attrition.model import DEFAULT_MODEL, LINEAR, TREES, Predictions, score, split
from attrition.ui import cards, chart, download, heading, panel
from attrition.validation import calibration


@st.cache_resource(
    max_entries=2, show_spinner="Fitting validation folds and calculating SHAP values…"
)
def predictions(frame: pd.DataFrame, name: str) -> Predictions:
    # Data is the bundled snapshot only. All callers treat this shared result as read-only.
    return score(frame, name)


def scenario(row: pd.DataFrame, result: Predictions) -> None:
    idx = row.index[0]
    sample = row.iloc[0]
    with st.container(key="panel_scenario"):
        panel(
            "What if conditions changed?",
            "Change one or more inputs to rescore a copy of this row.",
        )
        a, b, c = st.columns(3)
        overtime = a.selectbox(
            "Scenario overtime",
            ["No", "Yes"],
            index=int(sample.OverTime == "Yes"),
            key=f"hours_{idx}",
        )
        satisfaction = b.select_slider(
            "Job satisfaction",
            [1, 2, 3, 4],
            value=int(sample.JobSatisfaction),
            key=f"satisfaction_{idx}",
        )
        balance = c.select_slider(
            "Work-life balance",
            [1, 2, 3, 4],
            value=int(sample.WorkLifeBalance),
            key=f"balance_{idx}",
        )
        changed = result.scenario(row, overtime, satisfaction, balance)
        delta = (changed - result.scores.at[idx]) * 100
        st.html(
            f'<div class="insight">Scenario score &nbsp; <b>{changed:.1%}</b> &nbsp; ({delta:+.1f} percentage points from the original)</div>'
        )
        st.caption(
            "The original score and CSV stay unchanged. A change in model output cannot predict the effect of an intervention."
        )


def explorer(frame: pd.DataFrame, all_rows: pd.DataFrame) -> None:
    with st.container(
        horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"
    ):
        with st.container(width="content"):
            heading(
                "Risk explorer",
                f"Inspect out-of-sample scores for {len(frame):,} fictional records.",
                "Model insights",
            )
        name = st.selectbox("Scoring model", [LINEAR, TREES], width=225)
    result = predictions(all_rows, name)
    report = risk_report(frame, result.scores, name)
    counts = report.Band.value_counts()
    cards(
        [
            ("Cohort", f"{len(report):,}", "Sample records", "people"),
            ("High", f"{counts.High:,}", "Score ≥ 60%", "exit"),
            ("Medium", f"{counts.Medium:,}", "30% to < 60%", "percent"),
            ("Low", f"{counts.Low:,}", "Score < 30%", "check"),
        ]
    )
    with st.container(key="panel_sample"):
        left, right = st.columns([1.2, 1])
        with left:
            idx = st.selectbox(
                "Sample record",
                report.index.tolist(),
                format_func=lambda i: f"Row {i:04d} · {frame.at[i, 'JobRole']}",
                key="sample",
            )
            row = frame.loc[[idx]]
            person = row.iloc[0]
            st.caption(
                f"{person.Department} · {person.YearsAtCompany} years at company · Overtime {person.OverTime}"
            )
        with right:
            value = result.scores.at[idx]
            panel(f"{value:.1%} · {report.at[idx, 'Band']} band", "Estimated attrition score")
            st.progress(float(value))
            st.caption(
                f"Job satisfaction {person.JobSatisfaction}/4 · Work-life balance {person.WorkLifeBalance}/4"
            )
    a, b = st.columns(2)
    local = result.contributions.loc[idx]
    importance = result.contributions.loc[frame.index].abs().mean()
    with a, st.container(key="panel_local", gap="xsmall"):
        panel("Why this score?", "Positive values raise the score. Negative values lower it.")
        chart(
            charts.impacts(local, True),
            "Largest signed SHAP contributions to the selected row in log-odds.",
        )
    with b, st.container(key="panel_global", gap="xsmall"):
        panel("Cohort drivers", "Mean absolute SHAP across the filtered sample.")
        chart(
            charts.impacts(importance, False),
            "Most influential model inputs in this cohort by mean absolute log-odds.",
        )
    with st.expander("Inspect all SHAP values and inputs"):
        st.write(
            f"Base {result.base.at[idx]:+.3f} + contributions {local.sum():+.3f} = {result.base.at[idx] + local.sum():+.3f} log-odds. The logistic function converts that sum to the displayed score."
        )
        st.caption(
            "One-hot contributions are summed per field. Correlated features can share credit. Attributions describe associations in the model."
        )
        table = pd.DataFrame(
            {
                "Input": features(row).loc[idx].astype(str),
                "Row SHAP": local,
                "Mean |SHAP|": importance,
            }
        )
        st.dataframe(table.sort_values("Mean |SHAP|", ascending=False), width="stretch")
    scenario(row, result)
    with st.container(key="panel_report"):
        panel(
            "Ranked sample records",
            "Sorted by score. The bands are illustrative and have no employment decision rule.",
        )
        with st.container(
            horizontal=True, horizontal_alignment="distribute", vertical_alignment="bottom"
        ):
            band = st.selectbox("Score band", ["All bands", *reversed(BANDS)], width=190)
            selected = report if band == "All bands" else report.loc[report.Band == band]
            if not selected.empty:
                download(
                    f"Export {len(selected):,} rows",
                    selected.to_csv(index=False, float_format="%.4f").encode("utf-8-sig"),
                    "sample-scores.csv",
                )
        if selected.empty:
            st.info("No records in this band. Choose another band to see scores.")
        else:
            st.dataframe(
                selected.drop(columns="Model"),
                hide_index=True,
                width="stretch",
                height=min(393, len(selected) * 35 + 42),
                column_config={
                    "Score (%)": st.column_config.ProgressColumn(
                        min_value=0, max_value=100, format="%.2f%%"
                    )
                },
            )
        st.caption(
            "Row numbers refer to the bundled CSV. Downloads exclude pay, demographics, individual ratings and recorded outcomes."
        )


def review(all_rows: pd.DataFrame) -> None:
    report = read_report()
    summary = report["holdout"]
    heading(
        "Model evaluation",
        f"Selected by five-fold average precision on {report['development_rows']:,} development records.",
        "Validation",
    )
    cards(
        [
            ("Holdout", f"{summary['rows']:,}", f"{summary['exits']} departures", "people"),
            (
                "Average precision",
                f"{summary['average_precision']:.3f}",
                f"Baseline {summary['exits'] / summary['rows']:.3f}",
                "percent",
            ),
            ("ROC AUC", f"{summary['roc_auc']:.3f}", "Higher is better", "chart"),
            ("Brier score", f"{summary['brier']:.3f}", "Lower is better", "target"),
        ]
    )
    with st.container(key="panel_models"):
        panel("Model comparison", "Development folds only · Mean and sample standard deviation")
        rows = []
        for model, values in report["cross_validation"].items():
            row = {"Model": model}
            for label, field in [
                ("Average precision", "average_precision"),
                ("ROC AUC", "roc_auc"),
                ("Brier score", "brier"),
            ]:
                row[label] = f"{values['mean'][field]:.3f} ± {values['sd'][field]:.3f}"
            rows.append(row)
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(
            f"{DEFAULT_MODEL} ranked first by average precision. The cards above show its separate holdout results."
        )
    _, test = split(all_rows.Attrition)
    scores = predictions(all_rows, DEFAULT_MODEL).scores.loc[test]
    with st.container(key="panel_threshold"):
        panel(
            "Threshold explorer",
            f"See the precision and recall trade-off on the {summary['rows']} holdout rows.",
        )
        left, right = st.columns(2, gap="large")
        with left:
            cutoff = st.slider("Flag scores at or above (%)", 0, 100, 50, step=5)
            stats = threshold_metrics(all_rows.loc[test, "Attrition"], scores, cutoff / 100)
            st.write(
                f"**{stats['tp']}** of **{summary['exits']}** departures found · **{stats['fp']}** false alarms"
            )
            st.caption(
                "This control is for inspection only. Choose operational thresholds on separate validation data."
            )
        with right:
            for key in ["precision", "recall", "f1"]:
                st.progress(float(stats[key]), text=f"{key.capitalize()} · {stats[key]:.1%}")
        st.dataframe(
            [
                {"Observed": "Departed", "Flagged": stats["tp"], "Unflagged": stats["fn"]},
                {"Observed": "Stayed", "Flagged": stats["fp"], "Unflagged": stats["tn"]},
            ],
            hide_index=True,
            width="stretch",
        )
    with st.expander("Holdout calibration"):
        st.write(
            "Compare the average score with the fraction who left in each group. "
            "Groups include the upper endpoint. Small groups give uncertain estimates."
        )
        bins = calibration(all_rows.loc[test, "Attrition"], scores)
        for column in ["predicted", "observed"]:
            bins[column] = bins[column].map("{:.1%}".format)
        st.dataframe(
            bins.rename(
                columns={
                    "score_range": "Score range",
                    "rows": "Rows",
                    "predicted": "Mean score",
                    "observed": "Left",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "These are internal results on a fictional sample. Independent performance remains unknown."
        )
    with st.expander("Scoring method and limitations"):
        st.write(
            "Each development row is scored in its validation fold. Holdout rows use a separate fit on all development rows. No score uses its own row for fitting."
        )
        st.write(
            "Both models exclude age, gender and marital status. Other predictors can act as proxies. This sample has no documented forecast horizon or external validation."
        )
        st.write(
            "Linear explanations use the training feature means. XGBoost uses its native TreeSHAP contributions."
        )
        st.code(
            f"Benchmark v{report['version']} · Seed {report['seed']}\nSHA-256 {report['data_sha256']}"
        )
