from io import BytesIO

import pandas as pd
import pytest

from attrition.analytics import breakdown, cohort, risk_report, summary_csv
from attrition.model import DEFAULT_MODEL


def test_cohort_export_and_denominators(data, predictions):
    sales = cohort(data, "Sales", "All schedules", "All tenures")
    assert len(sales) == 446
    distribution = breakdown(sales, "Tenure")
    assert distribution.Employees.sum() == 446
    assert distribution.Departures.sum() == 92
    summary = pd.read_csv(BytesIO(summary_csv(sales)))
    assert summary.groupby("Breakdown").Employees.sum().eq(446).all()
    subset = cohort(sales, "Sales", "Yes", "1–2")
    assert subset.YearsAtCompany.between(1, 2).all() and subset.OverTime.eq("Yes").all()
    report = risk_report(subset, predictions.scores, DEFAULT_MODEL)
    assert set(report.index) == set(subset.index)
    assert report.Department.eq("Sales").all()
    assert report["Score (%)"].is_monotonic_decreasing
    assert list(report.columns) == ["Sample", "Department", "Score (%)", "Band", "Model"]


def test_band_endpoints_and_invalid_input(data):
    sample = data.iloc[:5]
    scores = pd.Series([0, 0.2999, 0.30, 0.60, 1])
    report = risk_report(sample, scores, DEFAULT_MODEL)
    assert report.Band.tolist() == ["High", "High", "Medium", "Low", "Low"]
    scores[0] = 1.01
    with pytest.raises(ValueError):
        risk_report(sample, scores, DEFAULT_MODEL)
    assert cohort(data, "Unknown", "No", "16+").empty
