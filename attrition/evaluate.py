"""Run with python -m attrition.evaluate to refresh the aggregate benchmark."""

import json
import platform

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from attrition.data import ROOT, TARGET, features, fingerprint, load_data
from attrition.model import (
    DEFAULT_MODEL,
    FOLDS,
    FOREST,
    LINEAR,
    SEED,
    TREES,
    folds,
    pipeline,
    split,
)

REPORT = ROOT / "models" / "metrics.json"


def threshold_metrics(y: pd.Series, scores: pd.Series, threshold: float) -> dict:
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one.")
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "f1": f1_score(y, predicted, zero_division=0),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def metrics(y: pd.Series, scores: pd.Series) -> dict:
    return {
        "average_precision": average_precision_score(y, scores),
        "roc_auc": roc_auc_score(y, scores),
        "brier": brier_score_loss(y, scores),
    }


def evaluate() -> dict:
    frame = load_data()
    x, y = features(frame), frame[TARGET]
    train, test = split(y)
    results = {}
    for name in (LINEAR, TREES, FOREST):
        values = []
        for fit, valid in folds(y.loc[train]):
            model = pipeline(name).fit(x.loc[fit], y.loc[fit])
            values.append(metrics(y.loc[valid], model.predict_proba(x.loc[valid])[:, 1]))
        table = pd.DataFrame(values)
        results[name] = {"mean": table.mean().to_dict(), "sd": table.std().to_dict()}
    winner = max(results, key=lambda key: results[key]["mean"]["average_precision"])
    if winner != DEFAULT_MODEL:
        raise ValueError("The CV winner changed. Review model selection before using the holdout.")
    selected = pipeline(winner).fit(x.loc[train], y.loc[train])
    scores = selected.predict_proba(x.loc[test])[:, 1]
    return {
        "version": 2,
        "data_sha256": fingerprint(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "seed": SEED,
        "folds": FOLDS,
        "development_rows": len(train),
        "cross_validation": results,
        "selected": winner,
        "holdout": {
            "rows": len(test),
            "exits": int(y.loc[test].sum()),
            **metrics(y.loc[test], scores),
            "at_0.5": threshold_metrics(y.loc[test], scores, 0.5),
        },
    }


def read_report() -> dict:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    if report["data_sha256"] != fingerprint() or report["selected"] != DEFAULT_MODEL:
        raise ValueError("Benchmark and data are inconsistent. Run python -m attrition.evaluate.")
    return report


if __name__ == "__main__":
    report = json.dumps(evaluate(), indent=2, allow_nan=False)
    REPORT.write_text(report + "\n", encoding="utf-8")
    print(report)
