"""Validate the sample snapshot and build deterministic, row-level features."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "employee_attrition.csv"
TARGET = "Attrition"
CATEGORICAL = ["BusinessTravel", "Department", "EducationField", "JobRole", "OverTime"]
RATINGS = [
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "RelationshipSatisfaction",
    "WorkLifeBalance",
]
TENURE = ["YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager"]
NUMERIC = [
    "DistanceFromHome",
    "Education",
    *RATINGS,
    "JobInvolvement",
    "JobLevel",
    "MonthlyIncome",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "PerformanceRating",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "YearsAtCompany",
    *TENURE,
]
DERIVED = ["IncomeExperienceRatio", "PromotionDelay", "EngagementScore", "WorkStressFlag"]


def fingerprint(path: Path = DATA) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(frame: pd.DataFrame) -> None:
    """Reject malformed records before fitting, aggregating or exporting any rows."""
    missing = set([TARGET, *NUMERIC, *CATEGORICAL]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    if frame.empty or not frame.index.is_unique or frame.duplicated().any():
        raise ValueError("The sample must have unique rows and indexes and cannot be empty.")
    if frame.isna().any().any():
        raise ValueError("The sample has missing values.")
    if set(frame[TARGET]) != {0, 1}:
        raise ValueError("Attrition must contain both 0 and 1.")
    if not frame.OverTime.isin(["Yes", "No"]).all():
        raise ValueError("OverTime must be Yes or No.")
    for col in CATEGORICAL:
        if not frame[col].astype(str).str.fullmatch(r"[A-Za-z][A-Za-z &_-]*").all():
            raise ValueError(f"Invalid category in {col}.")
    for col in NUMERIC:
        values = pd.to_numeric(frame[col], errors="coerce")
        if (
            not pd.api.types.is_numeric_dtype(frame[col])
            or not (np.isfinite(values) & (values >= 0) & (values % 1 == 0)).all()
        ):
            raise ValueError(f"{col} must contain non-negative integers.")
    if not frame[[*RATINGS, "JobInvolvement"]].isin(range(1, 5)).all().all():
        raise ValueError("Satisfaction, work-life balance and involvement must be 1–4.")
    if (frame.YearsAtCompany > frame.TotalWorkingYears).any() or frame[TENURE].gt(
        frame.YearsAtCompany, axis=0
    ).any().any():
        raise ValueError("Inconsistent tenure fields.")


def load_data(path: Path = DATA) -> pd.DataFrame:
    frame = pd.read_csv(path)
    validate(frame)
    return frame


def features(frame: pd.DataFrame) -> pd.DataFrame:
    """Allowlist predictors. Ignore demographics, identifiers, labels and unrelated rates."""
    x = frame[[*NUMERIC, *CATEGORICAL]].copy()
    x["IncomeExperienceRatio"] = x.MonthlyIncome / (1 + x.TotalWorkingYears)
    x["PromotionDelay"] = (x.YearsSinceLastPromotion > 3).astype(int)
    x["EngagementScore"] = x[RATINGS].sum(axis=1)
    x["WorkStressFlag"] = (
        (x.OverTime == "Yes") & (x.BusinessTravel == "Travel_Frequently")
    ).astype(int)
    return x
