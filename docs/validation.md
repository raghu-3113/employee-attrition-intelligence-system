# Independent evaluation guide

The app reports internal performance on a fictional IBM dataset. **No independent employer cohort has been evaluated.** The [healthcare example](https://www.kaggle.com/datasets/jpmiller/employee-attrition-for-healthcare) changes roles, departments and some labels from the same IBM sample. The [termination dataset](https://www.kaggle.com/datasets/HRAnalyticRepository/employee-attrition-data) is fictional and lacks required inputs. Neither establishes transfer to real employees.

## What the current holdout shows

The default pipeline trains on 1,176 development rows and scores 294 held-out rows. Open **Model evaluation → Holdout calibration** to compare mean scores with observed proportions. Each range includes its upper endpoint.

| Score range | Rows | Mean score | Observed departures |
| --- | ---: | ---: | ---: |
| 0–10% | 170 | 3.6% | 7.1% |
| Over 10% to 20% | 51 | 14.8% | 7.8% |
| Over 20% to 30% | 26 | 24.7% | 15.4% |
| Over 30% to 50% | 27 | 38.8% | 44.4% |
| Over 50% to 100% | 20 | 70.0% | 75.0% |

A model can rank rows well while estimating some probabilities poorly. The lowest group underestimated the observed rate. Only 20 observations fall above 50%, so small changes can move that group's rate considerably. Do not fit a correction on the holdout or interpret these scores as annual probabilities.

## When independent data is available

1. Use an approved, access-controlled environment. Obtain authorization for a **de-identified**, independent cohort with recorded outcomes. Keep the file and results outside the repository and public app. Never upload personnel records to a chat, issue or pull request.
2. Document employee inclusion rules, snapshot date, outcome window, which departures count, field definitions and units. Use one observation per person and features known before that window. Confirm no individuals or derived rows were used in development. The fictional source has no defined horizon, which limits comparability even after testing.
3. Match all 24 predictor definitions and the binary outcome. If the definitions or source units cannot be reconciled, stop and design a study for the local setting. Do not manufacture missing inputs. The current model is a demonstration with a narrow input contract.
4. Install the [runtime dependencies](../README.md#run-locally), then run the command from the repository root on the approved machine.

```bash
python -m attrition.validation "/secure/path/independent.csv"
```

The [offline command](../attrition/validation.py) uses a local UTF-8 CSV. It verifies the benchmark, refits the selected configuration on the original development split only and prints aggregate counts, prevalence, average precision, ROC AUC, Brier score, threshold metrics and calibration groups to standard output. It does not send data, save a model, update the benchmark or return row-level predictions. Treat small group summaries as confidential and follow local disclosure controls.

## Input contract

Use exactly these headers in any order. Exclude IDs, names, contact details and demographic fields.

```text
DistanceFromHome,Education,JobSatisfaction,EnvironmentSatisfaction,RelationshipSatisfaction,WorkLifeBalance,JobInvolvement,JobLevel,MonthlyIncome,NumCompaniesWorked,PercentSalaryHike,PerformanceRating,StockOptionLevel,TotalWorkingYears,TrainingTimesLastYear,YearsAtCompany,YearsInCurrentRole,YearsSinceLastPromotion,YearsWithCurrManager,BusinessTravel,Department,EducationField,JobRole,OverTime,Attrition
```

- Use 0 for stayed and 1 for left. Both outcomes must be present.
- Supply nonnegative integers in numeric columns. Satisfaction, involvement, performance and work-life balance use 1–4. Education and level use 1–5. Stock option level uses 0–3.
- Use the same category strings as the reference, including Yes or No for overtime. To inspect supported values locally, run the following command.

```bash
python -c "from attrition.data import CATEGORICAL, load_data; d=load_data(); print({c: sorted(d[c].unique()) for c in CATEGORICAL})"
```

The command rejects missing values, duplicate predictors, unrecognized categories and exact predictor matches with any reference row, even when labels change. It cannot detect all transformed duplicates, prove data rights, verify timing or guarantee statistical independence. The software tests use modified fixtures solely to exercise the command.

## Interpretation and next steps

Predefine acceptance criteria before inspecting results. Compare average precision with cohort prevalence, inspect calibration and quantify uncertainty. With appropriate approval, evaluate subgroup error rates, proxy effects and sample size. If a model needs adaptation, reserve a separate untouched test cohort. Do not use this demo to make individual employment decisions.
