# Employee Attrition Intelligence System

A Streamlit dashboard for exploring who left a workforce sample, comparing attrition models and explaining individual scores. It uses 1,470 fictional records from [IBM’s HR sample](data/README.md), including 237 departures. Every score comes from a model that excluded that record during fitting.

[Open the workforce dashboard](https://employee-attrition-intelligence-system-j2gwo8jkucucpgmjmfk4wx.streamlit.app/) · [Run locally](#run-locally) · [Model results](#model-results) · [Interview guide](docs/interview.md) · [Engineering review](docs/review.md)

![Workforce overview with tenure, retention, department and overtime comparisons](images/dashboard_homepage.png)

## What can you investigate?

- **Workforce overview** — Filter by department, overtime and tenure. Compare rates with counts, inspect satisfaction and work-life balance, and export the cohort summary.
- **Risk explorer** — Inspect a sample row with logistic regression or XGBoost. Compare signed SHAP values with average influence across the selected cohort. Change three inputs in a separate scenario and download only the selected score band.
- **Model evaluation** — Inspect holdout calibration and compare validation results. Move the threshold to see how many departures the model misses and how many false alarms it raises.

For example, 127 of 416 people with overtime left (30.5%), compared with 110 of 1,054 without overtime (10.4%). A staffing analyst could investigate differences in shift coverage, roles and tenure. The sample cannot establish that overtime caused the gap.

> **Scope**
> This is an educational analysis of a fixed snapshot. It has no documented forecast horizon, live HR connection or independent organizational validation. Do not use these scores for employment decisions.

## Check the demo link

Streamlit may put an idle demo to sleep. If you see a wake-up prompt, select it and wait for the dashboard to load.

On GitHub, **Actions → Check the demo link** opens the README link in a signed-out Chrome session. It checks the workforce overview, group analysis and retention summary. The same check runs when a pull request changes this README.

## Run locally

Use Python 3.12. From a checkout of this version, run the following commands at the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. Streamlit prints the local address. No credentials, environment variables or model downloads are required. The first visit to a scoring view fits the small models in memory. Later filter changes reuse those results.

## Guided demo

1. In **Overview**, choose Sales. The sample contains 446 Sales records and 92 departures. Compare the overtime groups and download the summary.
2. In **Risk explorer**, choose logistic regression and search for `0000`. Row numbers start at zero and identify positions in the sample CSV. Read the contribution chart, then change scenario overtime from Yes to No. The sample and exported scores remain unchanged.
3. Open **Model evaluation**. Lower the threshold from 50% to 30% and compare the additional detections with the additional false alarms. This page always uses the fixed evaluation split.

![Risk explorer with signed row contributions and cohort feature importance](images/employee_risk_prediction.png)

<details>
<summary>View the scenario comparison and ranked records</summary>

![Changing overtime for sample row 0000 and reviewing the original score table](images/scenario.png)

</details>

## Model results

The target is `Attrition`, with 1 for left and 0 for stayed. A stratified split with seed 42 reserves 294 rows for final evaluation. Five stratified folds within the remaining 1,176 rows compare three fixed configurations. **Average precision** is the selection metric because only 16.1% of the sample left. Accuracy alone would reward a model that always predicts retention.

| Model | Average precision ↑ | ROC AUC ↑ | Brier score ↓ |
| --- | ---: | ---: | ---: |
| Logistic regression | **0.647 ± 0.059** | **0.838 ± 0.033** | **0.091 ± 0.007** |
| XGBoost | 0.596 ± 0.053 | 0.816 ± 0.037 | 0.099 ± 0.010 |
| Random forest | 0.574 ± 0.068 | 0.813 ± 0.040 | 0.104 ± 0.006 |

Values are development-fold means ± sample standard deviations. Brier score is the mean squared error of the probability estimates. The selected logistic regression achieved **0.590 average precision**, **0.810 ROC AUC** and **0.098 Brier score** on the holdout. Its no-skill average precision reference is 47/294, or 0.160. See the [full precision results, versions and input hash](models/metrics.json).

| Holdout threshold | Departures found | False alarms | Departures missed | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50% | 15 | 5 | 32 | 75.0% | 31.9% |
| 30% | 27 | 20 | 20 | 57.4% | 57.4% |

The lower threshold finds 12 more departures while producing 15 more false alarms. This illustrates a trade-off. Choose thresholds on validation data before a future independent test. The Low, Medium and High display bands use 30% and 60% cutoffs for continuity with the original dashboard.

![Validation metrics and threshold explorer with the holdout confusion matrix](images/model_evaluation.png)

## How the system works

```mermaid
flowchart LR
    CSV[Sample CSV] --> V[Schema and range checks]
    V --> O[Observed cohort rates]
    V --> F[Row-level features]
    F --> D[Development split]
    F --> H[Holdout split]
    D --> C[Five-fold comparison]
    C --> M[Selected pipeline]
    M --> T[Holdout evaluation]
    H --> T
    C --> S[Out-of-fold scores]
    T --> S2[Holdout scores]
    S --> R[Explanations and scenarios]
    S2 --> R
    O --> UI[Streamlit dashboard]
    R --> UI
    T --> UI
```

- **Features** — An allowlist excludes the target, age, gender, marital status and three unexplained rate columns. Four row-level features capture income relative to experience, time since promotion, a sum of four ratings and the conjunction of frequent travel with overtime.
- **Training** — Each scikit-learn pipeline fits scaling and one-hot encoding on its training partition. The classifiers see the original class balance. This avoids interpolating category codes and changing the class prior through oversampling.
- **Scoring** — For each interactive model, five fits score validation rows and a sixth fit scores the holdout. Filters select existing rows by index. They never refit a model on a tiny subgroup.
- **Explanations** — Linear SHAP uses the training mean as its reference. XGBoost supplies native TreeSHAP values. One-hot contributions are grouped by field. The base plus signed contributions recovers the log-odds, and the logistic function recovers the displayed score.
- **Privacy** — Risk CSVs include sample row, department, score, band and model. They omit compensation, demographics, ratings and labels. Row numbers can still be linked to the public sample. Never substitute private personnel files in this public project.

## Repository map

| Path | Purpose |
| --- | --- |
| [streamlit_app.py](streamlit_app.py) | Navigation, caching and startup errors |
| [attrition/](attrition/) | Validation, features, models, evaluation, charts and views |
| [data/](data/) | Single source CSV |
| [models/](models/) | Versioned aggregate benchmark, with no executable pickle |
| [notebooks/](notebooks/) | Five steps from data inspection to explanation |
| [tests/](tests/) | Data, prediction, explanation, export and Streamlit checks |
| [reports/](reports/) | Original internship reports, describing the earlier implementation |
| [docs/](docs/) | Design decisions, verification, change inventory and interview preparation |

## Reproduce and test

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
ruff check .
ruff format --check .
python -m pytest -q
python -m attrition.evaluate
```

The last command refreshes `models/metrics.json`. Tests independently repeat the model comparison, check holdout results, reconstruct all scores from SHAP values and exercise filters and model controls. [GitHub Actions](.github/workflows/ci.yml) runs lint and tests on pushes and pull requests. Open the notebooks in a Jupyter-compatible editor using the same development environment.

## Deploy on Streamlit Community Cloud

Select `raghu-3113/employee-attrition-intelligence-system`, branch `main`, `streamlit_app.py` and Python 3.12. Keep the root `requirements.txt` and `.streamlit/config.toml`. No secrets are needed. Verify all three pages and one filtered CSV after deployment. [Community Cloud monitors the selected branch](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/edit-your-app) and updates the app when changes land.

## Limitations and next steps

The fictional source has no documented forecast horizon or verified income currency. The split reuses a previously studied dataset. A small holdout and potential proxy features limit generalization. SHAP describes model behavior, and a scenario changes model inputs only. The [independent evaluation guide](docs/validation.md) covers cohort selection, the offline validation command and privacy controls. Real-world use would require a time-based target, external validation, subgroup error analysis and access controls.

## Author and attribution

[Raghu Babu](https://github.com/raghu-3113) · [LinkedIn](https://www.linkedin.com/in/raghu-babu-654b96324/)
B.Tech, Artificial Intelligence & Data Science · Unified Mentor internship

[Original project report (PDF)](reports/employee_attrition_project_report.pdf) · [Editable report (DOCX)](reports/employee_attrition_project_report.docx)

The [sample data](data/README.md) comes from IBM HR Analytics Employee Attrition & Performance on Kaggle. The database is available under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) and its contents under [DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/). No separate software license has been specified.
