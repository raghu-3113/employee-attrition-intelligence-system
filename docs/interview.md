# Interview guide

## A short introduction

“I built an interactive workforce analytics project during my Unified Mentor internship. The current version separates observed attrition rates in a fictional IBM sample from model scores. It compares three classifiers on the same development folds and explains each displayed score using a model that never fitted that row. The most important result is the cost of the decision threshold. At 50%, the model found 15 of 47 departures and missed 32.”

## A three-minute walkthrough

| Time | Show | Point to make |
| --- | --- | --- |
| 0–45 seconds | Overview, then Sales | There are 92 departures among 446 Sales records. Group counts and rates answer different questions. The dotted reference stays at 16.1% for the full sample. |
| 45–90 seconds | Risk explorer, logistic regression, row 0000 | Explain the baseline and signed contributions. Overtime pushes the score up for this row. Open the full SHAP table to account for every term. |
| 90–120 seconds | Change scenario overtime to No | The score changes from 68.1% to 32.0%. This describes model sensitivity. It cannot tell us how that person's behavior would have changed. |
| 120–180 seconds | Model evaluation, 50% then 30% | The lower threshold catches 12 more departures and produces 15 additional false alarms. Discuss the cost of each error and how you would validate a policy. |

## Technical questions

### Why use logistic regression when the project already had XGBoost?

The original notebook hard-coded XGBoost as the saved model. Its own output showed a higher ROC AUC for logistic regression. In the revised comparison I set the criterion before looking at the holdout. Logistic regression had the highest five-fold average precision, 0.647, ahead of XGBoost at 0.596 and random forest at 0.574. It also had the lowest mean probability error. XGBoost remains available for inspecting nonlinear behavior. Fold variation and the small dataset limit any claim of superiority.

### Why average precision?

Only 237 of 1,470 rows have a departure. A classifier that always predicts retention is already 83.9% accurate and catches zero departures. Average precision measures how well the ranking concentrates departures near the top across recall levels. ROC AUC assesses ranking across both classes. The Brier score measures mean squared error of probabilities. A single Brier score cannot establish calibration in every subgroup.

### Where could leakage happen?

Fitting a scaler, vocabulary or resampling procedure on the full dataset would let validation data affect training. Passing the target into a feature transformation would be worse. Inspect [the predictor allowlist](../attrition/data.py) and [the split and pipeline code](../attrition/model.py). The four derived fields use one record at a time. Each fold learns its own preprocessing. Another risk is temporal leakage. Without timestamps we cannot prove all fields existed before the departure decision.

### Why remove SMOTE?

In the earlier notebook SMOTE ran after splitting, but interpolated numeric codes for nominal categories. A fractional department has no business meaning. Resampling also changes the prevalence seen by the model. The current experiment retains observed frequencies and evaluates ranking, probability error and threshold behavior separately. A future trial could compare class weights or a categorical-aware sampler inside validation folds.

### How can all 1,470 rows have out-of-sample scores?

The split reserves 294 rows. Within the other 1,176, each row is scored once in a validation fold using the remaining four folds. One additional fit on all development rows scores the 294 reserved rows. The dashboard joins results to the original row index. This is six fitted pipelines per interactive classifier, cached in memory. The final metrics use only the 294 holdout rows. The development folds influenced model selection, so pooled dashboard scores cannot substitute for independent evaluation.

### How do explanations work?

For logistic regression the contribution for transformed feature j is `weight[j] × (value[j] − training_mean[j])`. The base is the intercept plus the weighted training means. For XGBoost the booster returns tree-path-dependent SHAP contributions and a bias term. Summing the one-hot terms per source field preserves additivity. Apply `1 / (1 + exp(-log_odds))` to the base plus all contributions to recover the score. The tests verify this on every row for both models.

A SHAP value of +0.5 is a change in log-odds. It does not mean 50 percentage points. Correlated predictors can share influence, and the two explainers use different reference distributions.

### How do filters and scenarios avoid inconsistent results?

The app computes the cohort once for both analytical pages. Tables, feature summaries and exports use the same index. The scenario changes a copy and rebuilds derived features before calling the original row's fitted pipeline. Filters and scenarios never alter the cached models or the source file. The model evaluation page deliberately retains its fixed split.

### Why fit on demand instead of storing the model?

At this scale the six small fits are practical on the first scoring request. Caching eliminates repeated fits while exploring records. Removing the legacy pickle avoids loading executable serialized objects and removes the possibility of pairing an old model with a new encoding. At larger scale I would train offline, version the fitted preprocessing and estimator together, sign artifacts, test compatibility and monitor distribution shifts.

### How do you know where the data came from?

I reproduced the bundled CSV byte for byte from the [Kaggle v1 IBM sample](../data/README.md). Removing four columns and mapping the target to 0 and 1 accounts for all differences. These are fictional records. The mean prediction in the lowest holdout group was 3.6%, while 7.1% left. That gap is a reason to check calibration separately from ranking. I added an [offline evaluator](validation.md) for future independent testing.

### What would you require before real use?

Obtain an authorized, documented dataset with observation and outcome dates. Define a horizon, hold out a later period and group repeated observations by employee. Check calibration and error rates by relevant groups under appropriate governance. Excluding age, gender and marital status cannot remove proxy effects. Restrict access, suppress small groups and avoid individual employment decisions from this demonstration. Study voluntary team-level interventions with a separate evaluation design.

## Files worth opening during an interview

- [Model and explanation code](../attrition/model.py) shows the fold assignments, preprocessing and additivity calculation.
- [Benchmark generator](../attrition/evaluate.py) separates cross-validation from holdout reporting.
- [Model tests](../tests/test_model.py) check sample exclusion, threshold counts, scenario isolation and SHAP reconstruction.
- [Streamlit tests](../tests/test_app.py) show how to exercise interactive controls without a browser.
