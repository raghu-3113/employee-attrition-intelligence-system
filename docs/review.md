# Engineering review and handoff

Baseline [624957b](https://github.com/raghu-3113/employee-attrition-intelligence-system/tree/624957ba1bda0812fd7dc4af73cd01558ff1c1c8) contained a single Streamlit script, three CSVs, five notebooks, a pickled model, ten screenshots and the internship reports. It had no automated tests, workflow or license. The original author, reports and source CSV are preserved.

## Priorities and outcomes

| Priority | Before | After |
| --- | --- | --- |
| 1 · Data integrity | Departments and schedules appeared as numeric codes. Filtering left global explanations, rankings and exports unfiltered. | One validated source with readable names feeds all views. The CSV and ranked table use the same selected rows. |
| 1 · Evaluation | The notebook reported logistic regression ROC AUC of 0.751 and XGBoost of 0.742, then saved XGBoost. The dashboard also scored training rows in sample. | Five-fold development comparison by average precision, a separate holdout, and out-of-sample scores for both interactive estimators. |
| 1 · Privacy | The CSV exported the full feature set and target. A notebook output contained a local user path. | Narrow export schema, no cached notebook outputs, ignored secret files and no external scoring service. |
| 2 · Reliability | The app unpickled a model, called a private SHAP plotting function and repeated full-data work on widget changes. | Cached pipelines use public APIs. Local and cohort explanations share tested additive values. |
| 2 · User experience | A long scrolling page combined numbered histograms, a gauge and generic recommendations. | Three navigable views, human-readable rates, filtered summaries, a score bar, what-if controls and a threshold explorer. |
| 3 · Reproducibility | Dependencies had no versions. Source and cleaned data were byte-identical. Training lived only in notebooks. | Pinned direct dependencies, one input, shared Python modules, repeatable metrics, tests, GitHub Actions and updated screenshots. |

The historical and revised results use different preprocessing and evaluation practices. Treat them as records of different experiments. The original test split was previously inspected, so this is a reproducible internal comparison with no claim of external validation.

## Verification record

- Ran all five notebooks in order with fresh Python 3.12 kernels. The notebooks consume the same source and modules as the app.
- Installed the runtime in a separate clean environment, checked dependency compatibility and exercised the overview and XGBoost. A development environment audit with `pip-audit` reported no known vulnerabilities at the time of the check.
- Ran Ruff lint and formatting checks and 23 pytest tests. The tests include benchmark reproduction, SHAP additivity for all 1,470 rows of each interactive model, invalid data, an empty cohort, filters, scenario isolation and the confusion matrix.
- In Chromium, verified page navigation, Sales summary counts, a 20-row Sales high-band XGBoost download, a scenario change without a CSV change, sample selection, reset and a threshold change. Checked horizontal overflow at 360, 390, 820, 1,024 and 1,280 pixels. Captured the README screenshots at 1,500 × 1,080.
- Verified the local Streamlit health endpoint and the first [GitHub Actions run](https://github.com/raghu-3113/employee-attrition-intelligence-system/actions/runs/49008561146). A browser check confirmed that the public app was accessible and its source control linked to `main/streamlit_app.py`. Windows, macOS, private HR data and external validation remain untested.

## Change inventory

Paths are relative to the repository root. The old generated files and screenshots remain in the baseline history.

| Status | Files |
| --- | --- |
| Added · source and validation | `.gitattributes`, `attrition/verify_source.py`, `attrition/validation.py`, `tests/test_validation.py`, `data/README.md`, `docs/validation.md` |
| Added · core | `attrition/__init__.py`, `attrition/data.py`, `attrition/model.py`, `attrition/evaluate.py`, `attrition/analytics.py`, `models/metrics.json` |
| Added · dashboard | `attrition/ui.py`, `attrition/overview.py`, `attrition/explorer.py`, `attrition/charts.py`, `attrition/style.css`, `attrition/mark.svg`, `.streamlit/config.toml` |
| Added · tests and setup | `tests/conftest.py`, `tests/test_model.py`, `tests/test_analytics.py`, `tests/test_app.py`, `pyproject.toml`, `requirements-dev.txt`, `.github/workflows/ci.yml` |
| Added · documentation | `docs/review.md`, `docs/interview.md`, `images/model_evaluation.png`, `images/scenario.png` |
| Modified · application | `streamlit_app.py`, `requirements.txt`, `.gitignore` |
| Modified · notebooks | `notebooks/01_data_cleaning.ipynb`, `notebooks/02_eda.ipynb`, `notebooks/03_feature_engineering.ipynb`, `notebooks/04_model_building.ipynb`, `notebooks/05_model_explainability.ipynb` |
| Modified · documentation | `README.md`, `images/dashboard_homepage.png`, `images/employee_risk_prediction.png` |
| Retired · generated files | `data/cleaned_employee_attrition.csv`, `data/final_employee_attrition.csv`, `models/best_model.pkl` |
| Retired · screenshots | `images/attrition_distribution_analysis.png`, `images/business_recommendations.png`, `images/department_attrition_analysis.png`, `images/executive_kpi_section.png`, `images/global_feature_importance.png`, `images/high_risk_employee_analysis.png`, `images/overtime_attrition_analysis.png`, `images/shap_explainability_analysis.png` |

## Suggested pull request

**Title and squash commit**

`Make attrition scores out-of-sample and rebuild the filtered Streamlit dashboard`

**Description**

This change fixes a cohort mismatch that exported unfiltered data and replaces the legacy model pickle with reproducible preprocessing and evaluation. Logistic regression ranked first by development-fold average precision. XGBoost remains available with TreeSHAP explanations. The dashboard now separates observed rates, sample scores and evaluation metrics, with a scenario editor and an interactive threshold comparison.

The PR preserves the input CSV, internship reports, attribution and Streamlit entry point. It replaces redundant generated files and outdated screenshots. Review the holdout trade-off, verify the Sales export and use the [deployment checklist](../README.md#deploy-on-streamlit-community-cloud) after approval.

## Suggested GitHub About settings

**Description**
Explore employee attrition with Streamlit, compare three classifiers, inspect out-of-sample SHAP explanations and test precision–recall trade-offs.

**Topics**
`employee-attrition` · `hr-analytics` · `machine-learning` · `streamlit` · `scikit-learn` · `xgboost` · `shap` · `explainable-ai` · `plotly` · `python`

## Maintenance

Use a feature branch. Run the [local checks](../README.md#reproduce-and-test) before opening a pull request. Update the metrics and model notes together if features or configurations change. Use only the bundled sample for screenshots and test fixtures. Preserve the [dataset attribution and licenses](../data/README.md) when distributing the sample.
