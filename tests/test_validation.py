"""Exercise the offline tools without network access or real personnel data."""

import hashlib
import json

import pandas as pd
import pytest

from attrition import verify_source
from attrition.data import DATA, TARGET, fingerprint
from attrition.validation import INPUTS, calibration, check_cohort, evaluate_cohort


def test_source_normalization_and_hash_checks(data, tmp_path, monkeypatch):
    mock = data.copy()
    mock[TARGET] = mock[TARGET].map({1: "Yes", 0: "No"})
    mock[verify_source.REMOVED] = 1
    source = tmp_path / "fixture.csv"
    mock.to_csv(source, index=False)
    with pytest.raises(ValueError, match="original v1"):
        verify_source.verify(source)
    monkeypatch.setattr(
        verify_source, "SOURCE_SHA256", hashlib.sha256(source.read_bytes()).hexdigest()
    )
    assert verify_source.verify(source) == fingerprint()
    with pytest.raises(ValueError, match="normalized source"):
        verify_source.verify(source, source)


def test_calibration_includes_boundaries():
    rates = calibration(pd.Series([0, 1, 1, 0]), pd.Series([0, 0.1, 0.5, 1]))
    assert rates.rows.tolist() == [2, 1, 1]
    assert rates.predicted.tolist() == pytest.approx([0.05, 0.5, 1])
    assert rates.observed.tolist() == [0.5, 1, 0]
    with pytest.raises(ValueError):
        calibration(pd.Series([1]), pd.Series([1.1]))


def test_cohort_rejects_known_rows_and_wrong_schema(data):
    cohort = data[[*INPUTS, TARGET]].iloc[::-1].copy()
    cohort[TARGET] = 1 - cohort[TARGET]
    cohort["MonthlyIncome"] = cohort.MonthlyIncome.astype(float)
    with pytest.raises(ValueError, match="overlap"):
        check_cohort(cohort, data)
    with pytest.raises(ValueError, match="only"):
        check_cohort(cohort.assign(EmployeeID=0), data)
    with pytest.raises(ValueError, match="Unsupported category"):
        check_cohort(cohort.assign(JobRole="Unknown"), data)
    with pytest.raises(ValueError, match="outside"):
        evaluate_cohort(DATA)


def test_offline_evaluation_returns_aggregates_only(data, tmp_path):
    # Deliberately altered sample rows exercise the code path only, never validation evidence.
    fixture = data[[*INPUTS, TARGET]].iloc[:30].copy()
    fixture["MonthlyIncome"] += 1
    path = tmp_path / "fixture.csv"
    fixture.to_csv(path, index=False)
    result = evaluate_cohort(path)
    assert result["rows"] == 30
    assert result["departures"] == int(fixture.Attrition.sum())
    assert sum(b["rows"] for b in result["calibration"]) == 30
    assert 0 <= result["average_precision"] <= 1
    assert set(result) == {
        "model",
        "rows",
        "departures",
        "prevalence",
        "average_precision",
        "roc_auc",
        "brier",
        "at_0.5",
        "calibration",
    }
    assert "MonthlyIncome" not in json.dumps(result, allow_nan=False)
