"""Cohort selection, descriptive rates and minimal risk exports."""

import pandas as pd

BANDS = ["Low", "Medium", "High"]
TENURE_LABELS = ["<1", "1–2", "3–4", "5–7", "8–10", "11–15", "16+"]


def cohort(frame: pd.DataFrame, department: str, overtime: str, tenure: str) -> pd.DataFrame:
    mask = pd.Series(True, index=frame.index)
    if department != "All departments":
        mask &= frame.Department.eq(department)
    if overtime != "All schedules":
        mask &= frame.OverTime.eq(overtime)
    if tenure != "All tenures":
        mask &= tenure_groups(frame).eq(tenure)
    return frame.loc[mask]


def tenure_groups(frame: pd.DataFrame) -> pd.Series:
    return pd.cut(
        frame.YearsAtCompany, [-1, 0, 2, 4, 7, 10, 15, float("inf")], labels=TENURE_LABELS
    ).rename("Years at company")


def breakdown(frame: pd.DataFrame, by: str) -> pd.DataFrame:
    group = tenure_groups(frame) if by == "Tenure" else frame[by]
    summary = frame.groupby(group, observed=True).Attrition.agg(
        Employees="size", Departures="sum", Rate="mean"
    )
    if by == "OverTime":
        summary = summary.rename(index={"Yes": "Overtime", "No": "No overtime"})
    return summary


def summary_csv(frame: pd.DataFrame) -> bytes:
    rows = []
    for group in ["Department", "OverTime", "Tenure", "JobSatisfaction", "WorkLifeBalance"]:
        table = breakdown(frame, group).rename_axis("Group").reset_index()
        table["Group"] = table["Group"].astype(str)
        rows.append(table.assign(Breakdown=group))
    return pd.concat(rows).to_csv(index=False, float_format="%.6f").encode("utf-8-sig")


def risk_report(frame: pd.DataFrame, scores: pd.Series, name: str) -> pd.DataFrame:
    """Expose only sample row numbers, cohort labels and derived results."""
    selected = scores.loc[frame.index]
    if not selected.between(0, 1).all():
        raise ValueError("Expected scores in the range [0, 1].")
    bands = pd.cut(selected, bins=[0, 0.30, 0.60, 1.01], labels=BANDS, right=False)
    return pd.DataFrame(
        {
            "Sample": [f"Row {i:04d}" for i in frame.index],
            "Department": frame.Department,
            "Score (%)": selected * 100,
            "Band": bands,
            "Model": name,
        },
        index=frame.index,
    ).sort_values("Score (%)", ascending=False, kind="stable")
