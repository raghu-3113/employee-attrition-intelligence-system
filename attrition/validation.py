"""Offline aggregate evaluation of a separate, labeled CSV. No rows are exported."""

import argparse
import json
from pathlib import Path

import pandas as pd

from attrition.data import CATEGORICAL, NUMERIC, ROOT, TARGET, features, load_data, validate
from attrition.evaluate import metrics, read_report, threshold_metrics
from attrition.model import DEFAULT_MODEL, pipeline, split

INPUTS = NUMERIC + CATEGORICAL


def calibration(y: pd.Series, scores: pd.Series) -> pd.DataFrame:
    """Compare predicted and observed fractions in fixed score groups."""
    if not scores.index.equals(y.index) or not scores.between(0, 1).all():
        raise ValueError("Scores must align with labels and lie between zero and one.")
    groups = pd.cut(
        scores,
        [0, 0.1, 0.2, 0.3, 0.5, 1],
        labels=["0–10%", "10–20%", "20–30%", "30–50%", "50–100%"],
        include_lowest=True,
    )
    frame = pd.DataFrame({"label": y, "score": scores})
    return (
        frame.groupby(groups, observed=True)
        .agg(rows=("label", "size"), predicted=("score", "mean"), observed=("label", "mean"))
        .rename_axis("score_range")
        .reset_index()
    )


def check_cohort(cohort: pd.DataFrame, reference: pd.DataFrame) -> None:
    """Reject unsupported schemas and exact predictor overlap, independent of row IDs or labels."""
    if sorted(cohort.columns) != sorted([*INPUTS, TARGET]):
        raise ValueError("Supply only the model inputs and Attrition listed in docs/validation.md.")
    validate(cohort)
    for column in CATEGORICAL:
        if not cohort[column].isin(reference[column]).all():
            raise ValueError(f"Unsupported category in {column}. Review field definitions.")
    for column, maximum in {"JobLevel": 5, "Education": 5, "PerformanceRating": 4}.items():
        if not cohort[column].between(1, maximum).all():
            raise ValueError(f"Unsupported scale in {column}.")
    if cohort.StockOptionLevel.gt(3).any():
        raise ValueError("StockOptionLevel must be 0–3.")
    if cohort.duplicated(subset=INPUTS).any():
        raise ValueError("Repeated predictor rows require review before evaluation.")

    # Canonicalize numeric representation before matching, including 2 versus 2.0.
    def keys(frame: pd.DataFrame) -> pd.MultiIndex:
        return pd.MultiIndex.from_frame(frame[INPUTS].astype(dict.fromkeys(NUMERIC, "float64")))

    if keys(cohort).isin(keys(reference)).any():
        raise ValueError("Predictor overlap with the IBM sample. Use an independent cohort.")


def evaluate_cohort(path: Path) -> dict:
    if path.resolve().is_relative_to(ROOT):
        raise ValueError("Keep evaluation data outside the repository.")
    read_report()  # Fail closed if the reference snapshot or selected model changed.
    reference = load_data()
    cohort = pd.read_csv(path, compression=None)
    check_cohort(cohort, reference)
    train, _ = split(reference[TARGET])
    # Reproduce the exact holdout fit. The external labels are used only below for scoring.
    model = pipeline(DEFAULT_MODEL).fit(
        features(reference.loc[train]), reference.loc[train, TARGET]
    )
    scores = pd.Series(model.predict_proba(features(cohort))[:, 1], index=cohort.index)
    y = cohort[TARGET]
    return {
        "model": DEFAULT_MODEL,
        "rows": len(cohort),
        "departures": int(y.sum()),
        "prevalence": float(y.mean()),
        **metrics(y, scores),
        "at_0.5": threshold_metrics(y, scores, 0.5),
        "calibration": calibration(y, scores).to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="De-identified labeled CSV outside the repository.")
    args = parser.parse_args()
    try:
        result = evaluate_cohort(args.csv)
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
        parser.error("Cannot read the input. Check the file path and UTF-8 CSV format.")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
