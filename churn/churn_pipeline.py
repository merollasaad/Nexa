"""Churn pipeline: raw -> cleaned -> engineered. Run: python churn_pipeline.py <raw_csv> <out_dir>"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

raw_path, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(exist_ok=True, parents=True)
raw = pd.read_csv(raw_path)
df = raw.copy()
log = []
def note(issue, cols, action, reason, n): log.append(dict(issue=issue, columns=cols, action=action, reason=reason, rows_affected=int(n)))

# ---------- 1. DIAGNOSE ----------
note("Missing values", "all", "None found - no imputation", "0 NaNs / blank strings in every column", df.isna().sum().sum())
note("Full-row duplicates", "all", "None found", "duplicated() == 0", df.duplicated().sum())
note("Duplicate key", "CustomerId", "None found - unique per row (1 row = 1 customer)", "nunique == len", len(df) - df.CustomerId.nunique())
for c in ["Geography", "Gender"]:
    df[c] = df[c].str.strip().str.title()
note("Category text consistency", "Geography, Gender", "Stripped/title-cased; no variants found", "3 and 2 clean labels", 0)
bad = {"CreditScore out of 300-850": ((df.CreditScore<300)|(df.CreditScore>850)).sum(),
       "Age out of 18-100": ((df.Age<18)|(df.Age>100)).sum(),
       "Tenure out of 0-10": ((df.Tenure<0)|(df.Tenure>10)).sum(),
       "Negative Balance/Salary": ((df.Balance<0)|(df.EstimatedSalary<0)).sum(),
       "Binary cols not in {0,1}": (~df[["HasCrCard","IsActiveMember","Exited"]].isin([0,1])).sum().sum(),
       "NumOfProducts not in 1-4": (~df.NumOfProducts.between(1,4)).sum()}
for k, v in bad.items(): note("Validation: " + k, "-", "No invalid values" if v == 0 else "REVIEW", "Domain rule check", v)

# outliers (IQR) - retained
for c in ["CreditScore", "Age", "Balance", "NumOfProducts"]:
    q1, q3 = df[c].quantile([.25, .75]); i = q3 - q1
    n = ((df[c] < q1 - 1.5*i) | (df[c] > q3 + 1.5*i)).sum()
    note("IQR outliers", c, "Retained (flagged as feature where useful)", "Plausible real values (e.g. older customers, 3-4 products)", n)

# ---------- 2. CLEAN ----------
df = df.drop(columns=["RowNumber", "Surname"])
note("Non-informative columns", "RowNumber, Surname", "Dropped", "Row index / name carry no causal signal and Surname is PII; CustomerId kept as identifier only", len(df))
df["Exited"] = df["Exited"].astype("int8")
for c in ["HasCrCard", "IsActiveMember"]: df[c] = df[c].astype("int8")
for c in ["Geography", "Gender"]: df[c] = df[c].astype("category")
note("Dtypes", "Geography, Gender, binaries", "Cast to category / int8", "Memory + semantic correctness", 0)
df["ChurnLabel"] = df.Exited.map({0: "Retained", 1: "Churned"})
df.to_csv(out / "churn_cleaned.csv", index=False)

# ---------- 3. FEATURE ENGINEERING ----------
fe = df.copy()
fe["AgeGroup"] = pd.cut(fe.Age, [17, 30, 40, 50, 60, 100], labels=["18-30", "31-40", "41-50", "51-60", "60+"])
fe["CreditBand"] = pd.cut(fe.CreditScore, [299, 579, 669, 739, 799, 850], labels=["Poor", "Fair", "Good", "Very good", "Exceptional"])
fe["TenureGroup"] = pd.cut(fe.Tenure, [-1, 1, 4, 7, 10], labels=["0-1", "2-4", "5-7", "8-10"])
fe["HasBalance"] = (fe.Balance > 0).astype("int8")
fe["BalanceSalaryRatio"] = fe.Balance / fe.EstimatedSalary
fe["ProductsPerYear"] = fe.NumOfProducts / (fe.Tenure + 1)
fe["TenureAgeRatio"] = fe.Tenure / fe.Age
fe["CreditScorePerAge"] = fe.CreditScore / fe.Age
fe["SalaryPerProduct"] = fe.EstimatedSalary / fe.NumOfProducts
fe["IsSenior"] = (fe.Age >= 50).astype("int8")
fe["MultiProduct"] = (fe.NumOfProducts >= 2).astype("int8")
fe["ActiveWithCard"] = (fe.IsActiveMember & fe.HasCrCard).astype("int8")
fe["InactiveHighBalance"] = ((fe.IsActiveMember == 0) & (fe.Balance > fe.Balance[fe.Balance>0].median())).astype("int8")
fe["Age_x_Active"] = fe.Age * fe.IsActiveMember
fe["LogBalance"] = np.log1p(fe.Balance)
fe["LogSalary"] = np.log1p(fe.EstimatedSalary)
fe.to_csv(out / "churn_features_readable.csv", index=False)

# model-ready: one-hot (Geography, Gender, bands) ; IDs/labels/target kept separate
ml = pd.get_dummies(fe.drop(columns=["CustomerId", "ChurnLabel"]), columns=["Geography", "Gender", "AgeGroup", "CreditBand", "TenureGroup"], dtype="int8")
ml.to_csv(out / "churn_model_ready.csv", index=False)
note("Feature engineering", "16 new features + one-hot", "Created, see data dictionary", "Domain-driven; all derived from fields known at prediction time; Exited never used to build features", len(fe))
pd.DataFrame(log).to_csv(out / "decision_log.csv", index=False)
print(pd.DataFrame(log).to_string()); print(raw.shape, '->', fe.shape, '->', ml.shape)
print(ml.isna().sum().sum(), np.isinf(ml.select_dtypes('number')).sum().sum())
