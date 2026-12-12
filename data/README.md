# Data source and reuse

The public CSV contains **1,470 fictional records** from *IBM HR Analytics Employee Attrition & Performance*. The [Kaggle listing by pavansubhasht](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) credits IBM data scientists. This repository uses a transformed copy of version 1 (March 31, 2017). A byte comparison after normalization confirms the match. The download history of the original project is unknown.

## License notice

This sample database is available under the [Open Database License 1.0 (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/). Individual contents are available under the [Database Contents License 1.0 (DbCL)](https://opendatacommons.org/licenses/dbcl/1-0/). See [IBM's dataset license table](https://github.com/IBM/employee-attrition-aif360#dataset-license-details) and [Kaggle metadata](https://www.kaggle.com/api/v1/datasets/view/pavansubhasht/ibm-hr-analytics-attrition-dataset). Preserve attribution and follow the licenses, including applicable share-alike obligations, when redistributing the database or derivatives. These terms concern the sample data only.

## Reproduce the comparison

1. Download version 1 from the Kaggle listing and extract `WA_Fn-UseC_-HR-Employee-Attrition.csv` without resaving it in a spreadsheet.
2. From the repository root with the runtime requirements installed, run the command below. Pass the path to the extracted file.

```bash
python -m attrition.verify_source "/path/to/WA_Fn-UseC_-HR-Employee-Attrition.csv"
```

The [verifier](../attrition/verify_source.py) checks the original file hash, drops `EmployeeCount`, `EmployeeNumber`, `Over18` and `StandardHours`, maps `Attrition` from Yes/No to 1/0, and writes a CSV in memory using LF newlines. Its output matches [employee_attrition.csv](employee_attrition.csv) exactly. All 1,470 rows remain in source order. The normalized file contains 31 columns and 237 positive labels.

| File | SHA-256 |
| --- | --- |
| Original extracted CSV, 35 columns | `a5c31e38bd7fafc9bc333884eb181b06b41b8e5e488e8f7ccb27199fb3be7659` |
| Repository CSV, 31 columns | `31d527608eab56c0f20058a3b2fe0102a5f86d575d20cd0fe7b1ab638c961892` |

The source does not specify a prediction horizon, a documented observation window or a verified income currency. These data support an educational demonstration. A second copy of this dataset cannot serve as an independent evaluation.
