"""Static and data-derived tables for the Explore and Data-preparation tabs (ported from dashboard_final.py)."""
from __future__ import annotations

import pandas as pd

from loan_core import CAT_COLS, TARGET


def key_findings(df: pd.DataFrame) -> list:
    def pct(mask):
        s = df[mask]
        return f"{s[TARGET].mean():.0%}" if len(s) else "-"

    tmax, tmin = df["term_months"].max(), df["term_months"].min()
    return [
        (pct(df["Grade"].isin(["E", "F", "G"])), f"default for grades E-G, against {pct(df['Grade'].isin(['A', 'B']))} for grades A-B"),
        (pct(df["term_months"] == tmax), f"default on {tmax}-month loans, against {pct(df['term_months'] == tmin)} on {tmin}-month loans"),
        (pct(df["int_rate_pct"] >= 15), f"default at 15% interest or more, against {pct(df['int_rate_pct'] < 10)} under 10%"),
        (pct(df["dti"] > 20), f"default when DTI is above 20, against {pct(df['dti'] <= 10)} at 10 or below"),
    ]


def _n(x) -> str:
    return f"{int(x):,}"


def cleaning_decisions(raw: pd.DataFrame, n_test: int) -> pd.DataFrame:
    """Every cleaning check, what it found and what was done. `raw` = columns of loan_clean.csv only."""
    overall = raw[TARGET].mean()
    cats = CAT_COLS + ["sub_grade"]
    missing = raw.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    n_dup = int(raw.duplicated().sum())
    stray = {c: int((raw[c].astype(str) != raw[c].astype(str).str.strip()).sum()) for c in cats}
    variants = {c: raw[c].nunique() - raw[c].astype(str).str.strip().str.lower().nunique() for c in cats}
    clean_labels = " / ".join(str(raw[c].nunique()) for c in cats)

    def iqr_outliers(c):
        q1, q3 = raw[c].quantile([0.25, 0.75])
        k = 1.5 * (q3 - q1)
        return int(((raw[c] < q1 - k) | (raw[c] > q3 + k)).sum())

    rows = [
        ("Missing values", ", ".join(missing.index) if len(missing) else "all",
         f"{len(missing)} columns have NaNs - filled inside the model" if len(missing) else "None found - no imputation",
         (", ".join(f"{c}: {_n(v)}" for c, v in missing.head(4).items()) + (" ..." if len(missing) > 4 else "")) if len(missing) else "0 NaNs in every column",
         _n(raw.isna().any(axis=1).sum())),
        ("Imputation rule", "emp_length and other numbers", "Median fill, then standardised",
         "mths_since_last_delinq and mths_since_last_record: constant 120 (no event on file)", "-"),
        ("Full-row duplicates", "all", "None found" if n_dup == 0 else "Found - see rows",
         "duplicated() == 0" if n_dup == 0 else "duplicated().sum()", _n(n_dup)),
        ("Category text consistency", ", ".join(cats),
         "No variants found" if sum(variants.values()) + sum(stray.values()) == 0 else "Variants found - merge them",
         f"{clean_labels} clean labels", _n(sum(stray.values()) + sum(variants.values()))),
    ]
    rules = [
        ("Loan amount <= 0", raw["loan_amnt"] <= 0),
        ("Annual income <= 0", raw["annual_inc"] <= 0),
        ("Interest rate out of 0-40%", ~raw["int_rate_pct"].between(0, 40)),
        ("Negative DTI", raw["dti"] < 0),
        ("Negative revolving utilisation", raw["revol_util_pct"] < 0),
        ("Term not in {36, 60}", ~raw["term_months"].isin([36, 60])),
        ("Target not in {0, 1}", ~raw[TARGET].isin([0, 1])),
        ("Employment length out of 0-10", raw["emp_length"].notna() & ~raw["emp_length"].between(0, 10)),
    ]
    for label, mask in rules:
        rows.append((f"Validation: {label}", "-", "No invalid values" if mask.sum() == 0 else "Rows flagged - review them",
                     "Domain rule check", _n(mask.sum())))
    for c, act in (("annual_inc", "Retained (log1p in the model)"), ("revol_bal", "Retained (log1p in the model)"),
                   ("dti", "Retained (real values)"), ("loan_amnt", "Retained (real values)")):
        rows.append(("IQR outliers", c, act, "1.5 x IQR rule; large loans and incomes are plausible", _n(iqr_outliers(c))))
    rows += [
        ("Target balance", TARGET, "Kept as the label, stratified split", f"0 = No Default, 1 = Default ({overall:.1%} default)", _n(raw[TARGET].sum())),
        ("Dropped columns", "installment, pub_rec, addr_state", "Removed before modelling", "Not used by the final model", "-"),
        ("Sub-grade", "sub_grade", "A1...G5 mapped to 1...35", "Keeps the order from safest to riskiest", "-"),
        ("Categories", ", ".join(CAT_COLS), "One-hot encoded", "Models need numbers", "-"),
        ("Train / test split", "all rows", "80% train, 20% test", "Stratified, random_state=42", f"{_n(n_test)} test"),
    ]
    return pd.DataFrame(rows, columns=["Check", "Columns", "Finding / action", "Detail", "Rows"])


FEATURES = pd.DataFrame([
    ("sub_grade", "A1...G5 as 1...35", "Keeps the order from safest to riskiest"),
    ("annual_inc, revol_bal", "log1p then standardised", "Reduce skew"),
    ("mths_since_last_delinq, mths_since_last_record", "Missing filled with 120", "Missing usually means no such event on file"),
    ("purpose, home_ownership, verification_status", "One-hot encoding", "Model-ready matrix"),
    ("Grade, DTIBand, IncBand, RateBand, UtilBand, AmtBand", "Letter grade and value bands", "Used only for the Explore charts, never by the model"),
], columns=["Feature", "Definition", "Why"])

# Results copied from the modelling notebook (results_df); same test split.
MODEL_COMPARISON = pd.DataFrame([
    ("HistGradientBoosting", 0.961, 0.838, 0.764), ("Gradient Boosting", 0.937, 0.755, 0.691),
    ("Stacking", 0.932, 0.756, 0.687), ("Random Forest", 0.927, 0.743, 0.675),
    ("SVM RBF", 0.915, 0.634, 0.638), ("KNN", 0.913, 0.722, 0.674),
    ("Logistic Regression", 0.857, 0.549, 0.549), ("SVM Linear", 0.857, 0.550, 0.551),
    ("Decision Tree", 0.854, 0.526, 0.556),
], columns=["Model", "Test AUC", "PR-AUC", "F1 at best threshold"])
