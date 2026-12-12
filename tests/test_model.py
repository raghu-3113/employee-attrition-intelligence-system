import numpy as np
import pandas as pd
import pytest

from attrition.data import features, load_data, validate
from attrition.evaluate import evaluate, metrics, read_report, threshold_metrics
from attrition.model import DEFAULT_MODEL, TREES, folds, score, split


@pytest.mark.parametrize(
    "column,bad",
    [
        ("Attrition", 2),
        ("OverTime", "Maybe"),
        ("JobRole", "=FORMULA()"),
        ("JobSatisfaction", 5),
        ("YearsInCurrentRole", 99),
        ("MonthlyIncome", -20),
        ("Department", None),
    ],
)
def test_reject_malformed_rows(data, column, bad):
    broken = data.copy()
    broken.loc[0, column] = bad
    with pytest.raises(ValueError):
        validate(broken)


def test_reject_incomplete_data(data, tmp_path):
    with pytest.raises(ValueError, match="Missing columns"):
        validate(data.drop(columns="Attrition"))
    with pytest.raises(ValueError, match="unique"):
        validate(pd.concat([data, data.head(1)], ignore_index=True))
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "absent.csv")


def test_feature_contract(data):
    inputs = features(data)
    assert set(inputs).isdisjoint({"Age", "Gender", "MaritalStatus", "Attrition", "EmployeeNumber"})
    pd.testing.assert_frame_equal(
        inputs, features(data.assign(Attrition=1 - data.Attrition, ID=42))
    )
    assert inputs.at[0, "EngagementScore"] == 8
    assert inputs.at[0, "IncomeExperienceRatio"] == pytest.approx(5993 / 9)
    assert inputs.at[0, "WorkStressFlag"] == 0


def test_every_score_omits_its_own_row(data, predictions):
    train, test = split(data.Attrition)
    assert len(test) == 294 and len(train) == 1176
    for i, (fit, validation) in enumerate([*folds(data.Attrition.loc[train]), (train, test)]):
        assert fit.intersection(test).empty and fit.intersection(validation).empty
        assert predictions.fold_id.loc[validation].eq(i).all()
        scaler = predictions.models[i]["features"].named_transformers_["num"]
        assert scaler.n_samples_seen_ == len(fit)
        assert scaler.mean_[0] == pytest.approx(data.loc[fit, "DistanceFromHome"].mean())


@pytest.mark.parametrize("name", [DEFAULT_MODEL, TREES])
def test_shap_reconstructs_all_probabilities_and_scenarios(data, predictions, name):
    p = predictions if name == DEFAULT_MODEL else score(data, name)
    assert p.scores.index.equals(data.index)
    assert p.scores.between(0, 1).all()
    assert set(p.contributions) == set(features(data))
    logit = p.base + p.contributions.sum(axis=1)
    np.testing.assert_allclose(1 / (1 + np.exp(-logit)), p.scores, atol=1e-5)
    row = data.loc[[0]].copy()
    assert p.scenario(row, "Yes", 4, 1) == pytest.approx(p.scores[0], abs=1e-6)
    assert p.scenario(row, "No", 4, 1) != pytest.approx(p.scores[0])
    pd.testing.assert_frame_equal(row, data.loc[[0]])
    with pytest.raises(ValueError):
        p.scenario(row, "No", 0, 1)


def test_benchmark_matches_cached_scores(data, predictions):
    report = read_report()
    _, test = split(data.Attrition)
    actual = data.loc[test, "Attrition"]
    scores = predictions.scores.loc[test]
    for key, value in metrics(actual, scores).items():
        assert value == pytest.approx(report["holdout"][key], abs=1e-6)
    assert threshold_metrics(actual, scores, 0.5) == pytest.approx(report["holdout"]["at_0.5"])
    assert threshold_metrics(actual, scores, 1)["tp"] == 0
    with pytest.raises(ValueError):
        threshold_metrics(actual, scores, 1.1)


def test_development_comparison_reproduces():
    saved = read_report()
    current = evaluate()
    assert current["selected"] == saved["selected"]
    for name, results in current["cross_validation"].items():
        for statistic, scores in results.items():
            assert scores == pytest.approx(saved["cross_validation"][name][statistic], abs=1e-5)
