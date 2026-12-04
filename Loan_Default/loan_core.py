"""Data loading, model-input alignment, batch validation, scoring and hold-out evaluation.

Pure Python: no Streamlit or Plotly imports, so it can be tested on its own
(see check_deploy.py).
"""
from __future__ import annotations

import warnings
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

HERE = Path(__file__).parent
DATA_PATH = HERE / "loan_clean.csv"
MODEL_PATH = HERE / "loan_model.joblib"

TARGET = "loan_status"
CAT_COLS = ["purpose", "home_ownership", "verification_status"]
SINCE_COLS = ["mths_since_last_delinq", "mths_since_last_record"]
# has_* flags are exactly notna() of the matching "months since" column in the training data.
FLAG_FROM_SINCE = {"has_delinq": "mths_since_last_delinq", "has_record": "mths_since_last_record"}
OPTIONAL_INPUTS = set(SINCE_COLS) | set(FLAG_FROM_SINCE)   # may be absent from an uploaded CSV
NULLABLE = {"emp_length", *SINCE_COLS}                      # blanks are normal for these

# The pipeline expects sub_grade as 1..35 (A1..G5); the CSV stores letters.
SUB_GRADES = [f"{g}{i}" for g in "ABCDEFG" for i in range(1, 6)]
SUB_GRADE_TO_NUM = {s: i + 1 for i, s in enumerate(SUB_GRADES)}

# Split used in the notebook; re-creating it gives the same hold-out rows (AUC 0.961).
TEST_SIZE, SEED = 0.2, 42
MAX_BATCH_ROWS = 50_000
REQUIRED_KEYS = {"model", "threshold", "columns", "categories", "defaults"}

# ---------------------------------------------------------------- explore-tab columns
INF = np.inf
DTI_ORDER = ["<10", "10-15", "15-20", "20-25", "25-30", "30+"]
INC_ORDER = ["<30k", "30-50k", "50-75k", "75-100k", "100-150k", "150k+"]
RATE_ORDER = ["<8%", "8-11%", "11-14%", "14-17%", "17-20%", "20%+"]
UTIL_ORDER = ["<20%", "20-40%", "40-60%", "60-80%", "80%+"]
AMT_ORDER = ["<5k", "5-10k", "10-15k", "15-20k", "20-25k", "25-30k", "30k+"]
EXPLORE_DERIVED = ["result", "Grade", "TermLabel", "DTIBand", "IncBand", "RateBand", "UtilBand", "AmtBand"]


def _band(s: pd.Series, bins, labels) -> pd.Series:
    return pd.cut(s, bins=bins, labels=labels, right=False).astype(str)


def read_loans(path: Path = DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path.name}. Commit loan_clean.csv next to app.py.")
    raw = pd.read_csv(path)
    needed = [TARGET, "sub_grade", "term_months", "dti", "annual_inc", "int_rate_pct", "revol_util_pct", "loan_amnt", *CAT_COLS]
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise ValueError(f"{path.name} is missing expected columns: {missing}")
    return raw


def add_explore_columns(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["result"] = df[TARGET].map({0: "No Default", 1: "Default"})
    df["Grade"] = df["sub_grade"].str[0]
    df["TermLabel"] = df["term_months"].astype(str) + " months"
    df["DTIBand"] = _band(df["dti"], [-INF, 10, 15, 20, 25, 30, INF], DTI_ORDER)
    df["IncBand"] = _band(df["annual_inc"], [-INF, 30e3, 50e3, 75e3, 100e3, 150e3, INF], INC_ORDER)
    df["RateBand"] = _band(df["int_rate_pct"], [-INF, 8, 11, 14, 17, 20, INF], RATE_ORDER)
    df["UtilBand"] = _band(df["revol_util_pct"], [-INF, 20, 40, 60, 80, INF], UTIL_ORDER)
    df["AmtBand"] = _band(df["loan_amnt"], [-INF, 5e3, 10e3, 15e3, 20e3, 25e3, 30e3, INF], AMT_ORDER)
    return df


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return add_explore_columns(read_loans(path))


def source_columns(df: pd.DataFrame) -> list[str]:
    """Columns that came from loan_clean.csv (without the Explore-tab helper columns)."""
    return [c for c in df.columns if c not in EXPLORE_DERIVED]


# ---------------------------------------------------------------- model bundle
@dataclass(frozen=True)
class ModelBundle:
    model: object
    threshold: float
    columns: list
    categories: dict
    defaults: dict
    version_warnings: tuple
    sklearn_runtime: str


def load_bundle(path: Path = MODEL_PATH) -> ModelBundle:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path.name}. Commit loan_model.joblib next to app.py.")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        obj = joblib.load(path)
    if not isinstance(obj, dict):
        raise ValueError("loan_model.joblib should be a dict with keys " + ", ".join(sorted(REQUIRED_KEYS)))
    missing = REQUIRED_KEYS - obj.keys()
    if missing:
        raise ValueError(f"loan_model.joblib is missing keys: {sorted(missing)}")
    if not hasattr(obj["model"], "predict_proba"):
        raise ValueError("The saved model has no predict_proba.")
    threshold = float(obj["threshold"])
    if not 0 < threshold < 1:
        raise ValueError(f"Saved threshold {threshold} is not between 0 and 1.")
    version_warnings = tuple(str(w.message) for w in caught if issubclass(w.category, InconsistentVersionWarning))
    return ModelBundle(obj["model"], threshold, list(obj["columns"]), dict(obj["categories"]),
                       dict(obj["defaults"]), version_warnings, sklearn.__version__)


# ---------------------------------------------------------------- alignment with the training workflow
def _canonical_categories(s: pd.Series, allowed: list) -> pd.Series:
    """Trim and match case-insensitively; unknown values are kept as typed so they can be reported."""
    lookup = {a.lower(): a for a in allowed}

    def fix(v):
        if pd.isna(v):
            return np.nan
        t = str(v).strip()
        return lookup.get(t.lower(), t)

    return s.astype(object).map(fix)


def _sub_grade_to_number(s: pd.Series) -> pd.Series:
    """Accept 'B3' style letters or the numeric 1..35 code."""
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce").astype(float)
    cleaned = s.astype(object).map(lambda v: str(v).strip().upper() if pd.notna(v) else None)
    from_letters = pd.to_numeric(cleaned.map(lambda v: SUB_GRADE_TO_NUM.get(v, np.nan) if v is not None else np.nan),
                                 errors="coerce").astype(float)
    from_digits = pd.to_numeric(cleaned, errors="coerce").astype(float)
    return from_letters.fillna(from_digits)


def to_model_frame(df: pd.DataFrame, bundle: ModelBundle) -> pd.DataFrame:
    """Rows exactly as the pipeline saw them in training: model columns, numeric sub_grade, same order.

    Absent columns become NaN (has_* flags are derived from the months-since columns).
    """
    idx = df.index

    def col(name):
        return df[name] if name in df.columns else pd.Series(np.nan, index=idx, dtype=float)

    out = {}
    for c in bundle.columns:
        if c in CAT_COLS:
            out[c] = _canonical_categories(col(c), bundle.categories[c])
        elif c == "sub_grade":
            out[c] = _sub_grade_to_number(col(c))
        elif c in FLAG_FROM_SINCE and c not in df.columns:
            out[c] = pd.to_numeric(col(FLAG_FROM_SINCE[c]), errors="coerce").notna().astype(float)
        else:
            out[c] = pd.to_numeric(col(c), errors="coerce").astype(float)
    return pd.DataFrame(out, index=idx)[bundle.columns]


def training_ranges(df: pd.DataFrame, bundle: ModelBundle) -> dict:
    mf = to_model_frame(df, bundle)
    return {c: (float(mf[c].min()), float(mf[c].max())) for c in bundle.columns if c not in CAT_COLS}


def applicant_frame(values: dict, bundle: ModelBundle) -> pd.DataFrame:
    row = {c: values.get(c, np.nan) for c in bundle.columns}
    return to_model_frame(pd.DataFrame([row]), bundle)


def predict(bundle: ModelBundle, frame: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    t = bundle.threshold if threshold is None else threshold
    proba = bundle.model.predict_proba(frame[bundle.columns])[:, 1]
    # ">=" matches the notebook: pred_thr = (proba >= thr)
    return pd.DataFrame({"default_probability": proba, "predicted_default": (proba >= t).astype(int)}, index=frame.index)


# ---------------------------------------------------------------- batch validation
@dataclass
class BatchCheck:
    frame: pd.DataFrame | None
    errors: list
    warnings: list
    row_issues: pd.Series | None


def validate_batch(df: pd.DataFrame, bundle: ModelBundle, ranges: dict) -> BatchCheck:
    errors: list[str] = []
    if len(df) == 0:
        errors.append("The file has no rows.")
    if len(df) > MAX_BATCH_ROWS:
        errors.append(f"The file has {len(df):,} rows; the limit is {MAX_BATCH_ROWS:,}.")
    required = [c for c in bundle.columns if c not in OPTIONAL_INPUTS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        errors.append("Missing required column(s): " + ", ".join(missing))
    if errors:
        return BatchCheck(None, errors, [], None)

    frame = to_model_frame(df, bundle)
    issues = np.full(len(frame), "", dtype=object)
    summary: dict[str, int] = {}
    notes: list[str] = []

    def flag(mask, message):
        mask = np.asarray(mask, dtype=bool)
        k = int(mask.sum())
        if k:
            summary[message] = k
            issues[mask] = [f"{old}{message}; " for old in issues[mask]]

    for c in bundle.columns:
        if c not in df.columns:
            if c in FLAG_FROM_SINCE:
                notes.append(f"Column '{c}' not supplied: derived from '{FLAG_FROM_SINCE[c]}' being filled in.")
            else:
                notes.append(f"Column '{c}' not supplied: treated as 'no event on file' (blank).")
            continue
        supplied = df[c].notna().to_numpy()
        if c in CAT_COLS:
            flag(supplied & ~frame[c].isin(bundle.categories[c]).to_numpy(), f"unknown {c}")
            if c not in NULLABLE:
                flag(~supplied, f"missing {c}")
            continue
        blank = frame[c].isna().to_numpy()
        flag(supplied & blank, "unrecognised sub_grade" if c == "sub_grade" else f"non-numeric {c}")
        if c not in NULLABLE:
            flag(~supplied & blank, f"missing {c}")
        lo, hi = ranges[c]
        v = frame[c].to_numpy()
        with np.errstate(invalid="ignore"):
            flag((v < lo) | (v > hi), f"{c} outside training range ({lo:g} to {hi:g})")

    term = frame["term_months"]
    flag((term.notna() & ~term.isin([36, 60])).to_numpy(), "term_months is not 36 or 60")
    flag((frame["open_acc"] > frame["total_acc"]).to_numpy(), "open_acc greater than total_acc")
    for flag_col, since_col in FLAG_FROM_SINCE.items():
        if flag_col in df.columns:
            expected = frame[since_col].notna().astype(float)
            flag((frame[flag_col].notna() & (frame[flag_col] != expected)).to_numpy(), f"{flag_col} disagrees with {since_col}")

    row_issues = pd.Series([s.rstrip("; ") for s in issues], index=frame.index)
    warns = [f"{k:,} row(s): {m}" for m, k in sorted(summary.items(), key=lambda kv: -kv[1])] + notes
    return BatchCheck(frame, [], warns, row_issues)


# ---------------------------------------------------------------- hold-out evaluation
@dataclass
class Evaluation:
    X_test: pd.DataFrame
    y_test: pd.Series
    proba: np.ndarray
    fpr: np.ndarray
    tpr: np.ndarray
    auc: float
    importance: pd.Series


def evaluate(bundle: ModelBundle, df: pd.DataFrame) -> Evaluation:
    """Score the saved model on the notebook's 20% stratified hold-out (same split parameters)."""
    X = to_model_frame(df, bundle)
    y = df[TARGET]
    _, X_te, _, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    proba = bundle.model.predict_proba(X_te)[:, 1]
    fpr, tpr, _ = roc_curve(y_te, proba)
    sample = X_te.sample(min(1500, len(X_te)), random_state=SEED)
    perm = permutation_importance(bundle.model, sample, y_te.loc[sample.index], scoring="roc_auc",
                                  n_repeats=3, random_state=SEED, n_jobs=1)
    importance = pd.Series(perm.importances_mean, index=X.columns).sort_values().tail(10)
    return Evaluation(X_te, y_te, proba, fpr, tpr, float(roc_auc_score(y_te, proba)), importance)


def metrics_at(ev: Evaluation, threshold: float) -> dict:
    pred = (ev.proba >= threshold).astype(int)
    y = ev.y_test.to_numpy()
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "confusion": confusion_matrix(y, pred, labels=[0, 1])}


def template_frame(df: pd.DataFrame, ev: Evaluation, bundle: ModelBundle, n: int = 5) -> pd.DataFrame:
    """A few held-out (never trained on) loans in the upload format, with letter sub-grades."""
    return df.loc[ev.X_test.index[:n], bundle.columns].reset_index(drop=True)


# ---------------------------------------------------------------- startup self-check
Check = namedtuple("Check", "label ok detail")


def check_alignment(bundle: ModelBundle, df: pd.DataFrame) -> list:
    checks = []
    if bundle.version_warnings:
        checks.append(Check("scikit-learn version", False, bundle.version_warnings[0]))
    else:
        checks.append(Check("scikit-learn version", True, f"{bundle.sklearn_runtime}, model loaded with no version warning"))
    missing = [c for c in bundle.columns if c not in df.columns]
    checks.append(Check("Model columns in loan_clean.csv", not missing,
                        f"all {len(bundle.columns)} present" if not missing else f"missing: {missing}"))
    for c in CAT_COLS:
        if c in df.columns:
            unseen = sorted(set(df[c].dropna().unique()) - set(bundle.categories[c]))
            checks.append(Check(f"Categories: {c}", not unseen,
                                "match the model" if not unseen else f"in data but not in model: {unseen}"))
    try:
        p = predict(bundle, to_model_frame(df.head(5), bundle))["default_probability"]
        ok = bool(np.isfinite(p).all() and p.between(0, 1).all())
        checks.append(Check("Smoke prediction", ok, "5 rows scored, probabilities in [0, 1]" if ok else "invalid probabilities"))
    except Exception as exc:  # noqa: BLE001 - reported to the user
        checks.append(Check("Smoke prediction", False, f"{type(exc).__name__}: {exc}"))
    checks.append(Check("Trained threshold", True, f"{bundle.threshold:.4f}"))
    return checks
