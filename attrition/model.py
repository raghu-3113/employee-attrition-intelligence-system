"""Shared evaluation splits, pipelines, out-of-sample scores and additive explanations."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import DMatrix, XGBClassifier

from attrition.data import CATEGORICAL, DERIVED, NUMERIC, TARGET, features

SEED = 42
FOLDS = 5
LINEAR = "Logistic regression"
TREES = "XGBoost"
FOREST = "Random forest"
DEFAULT_MODEL = LINEAR  # Highest development-set cross-validation AP, see models/metrics.json.


def pipeline(name: str) -> Pipeline:
    """Fit all learned transformations independently within each training fold."""
    candidates = {
        LINEAR: LogisticRegression(alpha=4, max_iter=1000),
        TREES: XGBClassifier(
            max_depth=3, n_estimators=120, learning_rate=0.05, random_state=SEED, n_jobs=1
        ),
        FOREST: RandomForestClassifier(n_estimators=150, min_samples_leaf=4, random_state=SEED),
    }
    if name not in candidates:
        raise ValueError("Unknown estimator.")
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC + DERIVED),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )
    return Pipeline([("features", preprocess), ("model", candidates[name])])


def split(y: pd.Series) -> tuple[pd.Index, pd.Index]:
    """Return row labels, never positions within a filtered table."""
    train, test = train_test_split(y.index, test_size=0.2, stratify=y, random_state=SEED)
    return train, test


def folds(y: pd.Series) -> Iterator[tuple[pd.Index, pd.Index]]:
    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for train, valid in cv.split(y, y):
        yield y.index[train], y.index[valid]


def explain(
    fitted: Pipeline, x: pd.DataFrame, background: pd.DataFrame
) -> tuple[pd.Series, pd.DataFrame]:
    """Return base and grouped SHAP values in raw log-odds, one column per input."""
    transformer = fitted["features"]
    z = transformer.transform(x)
    estimator = fitted["model"]
    encoder = transformer.named_transformers_["cat"]
    categories = encoder.categories_
    names = (
        NUMERIC
        + DERIVED
        + [col for col, levels in zip(CATEGORICAL, categories, strict=True) for _ in levels]
    )
    if isinstance(estimator, LogisticRegression):
        # Interventional linear SHAP: E[standardized X] = 0, E[dummy] = training frequency.
        center = transformer.transform(background).mean(axis=0)
        weights = estimator.coef_[0]
        contributions = (z - center) * weights
        base = np.full(len(x), estimator.intercept_[0] + center @ weights)
    elif isinstance(estimator, XGBClassifier):
        values = estimator.get_booster().predict(DMatrix(z, nthread=1), pred_contribs=True)
        base, contributions = values[:, -1], values[:, :-1]
    else:
        raise ValueError("No explainer for this benchmark.")
    grouped = pd.DataFrame(contributions, columns=names, index=x.index).T.groupby(level=0).sum().T
    return pd.Series(base, index=x.index), grouped


@dataclass(frozen=True)
class Predictions:
    scores: pd.Series
    base: pd.Series
    contributions: pd.DataFrame
    fold_id: pd.Series
    models: tuple[Pipeline, ...]

    def scenario(self, row: pd.DataFrame, overtime: str, satisfaction: int, balance: int) -> float:
        """Change only a copy, recomputing derived inputs with the original fold's model."""
        if (
            len(row) != 1
            or overtime not in ("Yes", "No")
            or satisfaction not in range(1, 5)
            or balance not in range(1, 5)
        ):
            raise ValueError("Choose one sample and valid scenario values.")
        changed = row.assign(
            OverTime=overtime, JobSatisfaction=satisfaction, WorkLifeBalance=balance
        )
        model = self.models[self.fold_id.at[row.index[0]]]
        return float(model.predict_proba(features(changed))[0, 1])


def score(frame: pd.DataFrame, name: str = DEFAULT_MODEL) -> Predictions:
    """Cross-fit development rows and score holdout rows with all development data."""
    if name not in (LINEAR, TREES):
        raise ValueError("Choose an explainable model.")
    x, y = features(frame), frame[TARGET]
    train, test = split(y)
    batches = [*folds(y.loc[train]), (train, test)]
    models, parts, effects = [], [], []
    for i, (fit, evaluate) in enumerate(batches):
        model = pipeline(name).fit(x.loc[fit], y.loc[fit])
        subset = x.loc[evaluate]
        base, impact = explain(model, subset, x.loc[fit])
        probability = model.predict_proba(subset)[:, 1]
        parts.append(pd.DataFrame({"score": probability, "base": base, "fold": i}, index=evaluate))
        effects.append(impact)
        models.append(model)
    aligned = pd.concat(parts, verify_integrity=True).loc[frame.index]
    return Predictions(
        aligned.score,
        aligned.base,
        pd.concat(effects).loc[frame.index],
        aligned.fold,
        tuple(models),
    )
