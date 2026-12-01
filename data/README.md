# Dataset

Dataset: IBM Telco Customer Churn
Source: IBM Public sample dataset

File: telco_churn.csv

Each row represents a customer. The target variable is Churn, which indicates whether the customer left the telecommunications company. 
The raw dataset is stored unchanged
## Added audit note
The actual uploaded file is `telco_churn.xlsx` and target is `Churn Value`.
7,043 unique customers; 1,869 churned. Original workbook is preserved locally.
Only 11 Total Charges values fail numeric conversion; all are at zero tenure.
The corrected allowlist excludes Churn Score, CLTV and all outcome/identifier
columns. Historical derived datasets are retained for learning, not deployment.
Do not publish the workbook or row-level artifacts until dataset redistribution
permission has been verified. Use a legitimate copy of the IBM sample dataset to
reproduce training. The public dashboard uses only aggregate reports and a
synthetic profile plus compact inference weights.
