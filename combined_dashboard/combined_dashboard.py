"""LOAN DEFAULT + BANK CHURN: one dashboard, one file (Dash + Plotly).

Install: pip install -r requirements.txt
Run:     python combined_dashboard.py
Open:    http://127.0.0.1:8050

Keep these CSVs in the same folder as this file:
  loan_clean.csv, churn_features_readable.csv, churn_clusters.csv,
  cluster_profiles.csv, churn_model_ready.csv, decision_log.csv
"""
from pathlib import Path
from types import SimpleNamespace

import dash_bootstrap_components as dbc
from dash import Dash, Input, Output, dcc, html
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

HERE = Path(__file__).parent

# ============================================================
# 0. SHARED STYLE + SMALL COMPONENT HELPERS
# ============================================================
BLUE, DARK, TEAL, RED, MUTED = "#2563eb", "#17243a", "#16a6a0", "#ef7079", "#758399"
TEAL_RET, RED_DARK, ORANGE, PURPLE = "#2f6fb0", "#c2410c", "#f6a34d", "#a855f7"
PANEL = {"background": "#fff", "border": "1px solid #e7edf5", "borderRadius": "18px", "padding": "20px", "height": "100%"}
HERO = {"background": "linear-gradient(115deg,#101f3a,#1d3976 70%,#2755a1)", "borderRadius": "22px",
        "padding": "35px", "color": "white", "marginBottom": "22px"}
H5 = {"fontWeight": "750", "fontSize": "17px"}
SUB = {"color": MUTED, "fontSize": "12px"}


def metric_card(title, vid, accent=BLUE):
    return html.Div([
        html.Div(style={"width": "31px", "height": "4px", "background": accent, "borderRadius": "8px", "marginBottom": "15px"}),
        html.Div(title, style={"fontSize": "12px", "fontWeight": "700", "textTransform": "uppercase", "color": MUTED}),
        html.H3(id=vid, children="—", style={"fontWeight": "800", "marginTop": "8px", "fontSize": "29px"}),
    ], style=PANEL)


def chart_panel(title, sub, gid, h=315):
    return html.Div([html.H5(title, style=H5), html.P(sub, style=SUB),
                     dcc.Graph(id=gid, style={"height": f"{h}px"}, config={"displayModeBar": False})], style=PANEL)


def static_panel(title, sub, fig, h=315, style=PANEL):
    return html.Div([html.H5(title, style=H5), html.P(sub, style=SUB),
                     dcc.Graph(figure=fmt(fig), style={"height": f"{h}px"}, config={"displayModeBar": False})], style=style)


def finding_card(big, text):
    return html.Div([html.Div(big, style={"fontSize": "26px", "fontWeight": "800", "color": RED}),
                     html.Div(text, style={"fontSize": "13px", "color": MUTED})], style=PANEL)


def table_panel(title, sub, frame):
    return html.Div([html.H5(title, style=H5), html.P(sub, style=SUB),
                     dbc.Table.from_dataframe(frame, striped=False, bordered=False, hover=True, size="sm", responsive=True)], style=PANEL)


def fmt(fig):
    fig.update_layout(template="plotly_white", margin={"l": 25, "r": 20, "t": 18, "b": 25},
                      legend={"orientation": "h", "y": -0.22}, colorway=[BLUE, TEAL, RED])
    return fig


def dd(label, vid, options, md, value="All"):
    return dbc.Col([html.Label(label, className="fw-bold mb-2"),
                    dcc.Dropdown(id=vid, options=options, value=value, clearable=False)], md=md)


def field(label, comp, md=3):
    return dbc.Col([html.Label(label, className="fw-bold mb-1", style={"fontSize": "12px"}), comp], md=md, className="mb-3")


def num_in(vid, value, step=None, lo=None, hi=None):
    return dcc.Input(id=vid, type="number", value=value, step=step, min=lo, max=hi, debounce=False,
                     className="form-control", style={"borderRadius": "8px", "borderColor": "#d5deeb", "height": "36px"})


def sel(vid, options, value):
    return dcc.Dropdown(id=vid, options=options, value=value, clearable=False)


def yes_no(vid, value):
    return sel(vid, [{"label": "Yes", "value": 1}, {"label": "No", "value": 0}], int(value))


TAB = {"border": "none", "background": "transparent", "color": MUTED, "padding": "10px 14px", "fontWeight": "500"}
TAB_ON = {"border": "none", "borderBottom": f"3px solid {BLUE}", "background": "transparent",
          "color": DARK, "padding": "10px 14px", "fontWeight": "700"}


def tab(label, value, children):
    return dcc.Tab(label=label, value=value, children=children, style=TAB, selected_style=TAB_ON)


def tabs(tid, value, children):
    return dcc.Tabs(id=tid, value=value, children=children, style={"height": "46px"},
                    parent_style={"borderBottom": "1px solid #e7edf5", "marginBottom": "18px"},
                    colors={"border": "transparent", "primary": BLUE, "background": "transparent"})


def section_head(title, sub):
    return html.Div([html.H2(title, style={"fontWeight": "800", "fontSize": "30px", "marginTop": "22px"}),
                     html.P(sub, style={"color": MUTED, "fontSize": "15px"})])


def decisions_table(rows):
    head = html.Thead(html.Tr([html.Th(h, style={"color": MUTED, "fontSize": "12px", "fontWeight": "600",
                                                  "textAlign": "right" if h == "Rows" else "left"})
                               for h in ("Check", "Columns", "Finding / action", "Rows")]))
    body = html.Tbody([html.Tr([
        html.Td(chk, style={"fontWeight": "500"}), html.Td(cols),
        html.Td([html.Div(act, style={"fontWeight": "500"}), html.Div(det, style={"fontSize": "12px", "color": MUTED})]),
        html.Td(n, style={"textAlign": "right"}),
    ]) for chk, cols, act, det, n in rows])
    return dbc.Table([head, body], hover=True, size="sm", responsive=True)


def gauge(prob, thr, color):
    """Half-circle gauge: the arc fills to the probability, the dark needle marks the decision threshold."""
    fig = go.Figure(go.Indicator(mode="gauge", value=prob * 100, gauge={
        "shape": "angular",
        "axis": {"range": [0, 100], "tickvals": [0, 25, 50, 75, 100], "ticktext": ["0%", "25%", "50%", "75%", "100%"],
                 "tickfont": {"size": 11, "color": MUTED}},
        "bar": {"color": color, "thickness": 0.45}, "bgcolor": "#fde8ea", "borderwidth": 0,
        "threshold": {"line": {"color": DARK, "width": 4}, "thickness": 0.9, "value": thr * 100}}))
    fig.update_layout(margin={"l": 30, "r": 30, "t": 20, "b": 10}, paper_bgcolor="rgba(0,0,0,0)", height=300)
    return fig


def result_card(sub, big_id, verdict_id, gauge_id, note_id):
    return html.Div([html.H5("Model result", style=H5), html.P(sub, style=SUB),
                     html.Div(id=big_id, style={"fontSize": "52px", "fontWeight": "800", "marginTop": "14px"}),
                     html.Div(id=verdict_id, style={"fontWeight": "700", "fontSize": "15px"}),
                     dcc.Graph(id=gauge_id, style={"height": "300px"}, config={"displayModeBar": False}),
                     html.P(id=note_id, style=SUB)], style=PANEL)


def verdict_for(prob, thr, avg, noun, high_text, low_text):
    flagged = prob >= thr
    return (f"{prob:.1%}", high_text if flagged else low_text,
            {"fontWeight": "700", "fontSize": "15px", "color": RED if flagged else TEAL},
            gauge(prob, thr, RED if flagged else TEAL),
            f"Average {noun} rate in the data: {avg:.1%}. This is {prob / avg:.1f}x that. Threshold used: {thr:g}.")


# ============================================================
# 1. LOAN DEFAULT: data + model (same steps as dashboard_final.py)
# ============================================================
def build_loan():
    raw = pd.read_csv(HERE / "loan_clean.csv")
    df = raw.copy()
    df["result"] = df["loan_status"].map({0: "No Default", 1: "Default"})
    df["Grade"] = df["sub_grade"].str[0]
    df["TermLabel"] = df["term_months"].astype(str) + " months"

    def band(s, bins, labels):
        return pd.cut(s, bins=bins, labels=labels, right=False).astype(str)

    INF = np.inf
    DTI_ORDER = ["<10", "10-15", "15-20", "20-25", "25-30", "30+"]
    INC_ORDER = ["<30k", "30-50k", "50-75k", "75-100k", "100-150k", "150k+"]
    RATE_ORDER = ["<8%", "8-11%", "11-14%", "14-17%", "17-20%", "20%+"]
    UTIL_ORDER = ["<20%", "20-40%", "40-60%", "60-80%", "80%+"]
    AMT_ORDER = ["<5k", "5-10k", "10-15k", "15-20k", "20-25k", "25-30k", "30k+"]
    df["DTIBand"] = band(df["dti"], [-INF, 10, 15, 20, 25, 30, INF], DTI_ORDER)
    df["IncBand"] = band(df["annual_inc"], [-INF, 30e3, 50e3, 75e3, 100e3, 150e3, INF], INC_ORDER)
    df["RateBand"] = band(df["int_rate_pct"], [-INF, 8, 11, 14, 17, 20, INF], RATE_ORDER)
    df["UtilBand"] = band(df["revol_util_pct"], [-INF, 20, 40, 60, 80, INF], UTIL_ORDER)
    df["AmtBand"] = band(df["loan_amnt"], [-INF, 5e3, 10e3, 15e3, 20e3, 25e3, 30e3, INF], AMT_ORDER)

    GRADES = sorted(df["Grade"].unique())
    TERMS = sorted(df["term_months"].unique())
    TERM_LABELS = [f"{t} months" for t in TERMS]
    PURPOSES = list(df.groupby("purpose")["loan_status"].mean().sort_values().index)  # low -> high
    OVERALL_RATE = df["loan_status"].mean()

    # ---- model: HistGradientBoosting (Test AUC 0.961 in the notebook)
    X = raw.drop(columns=["loan_status", "installment", "pub_rec", "addr_state"])
    y = raw["loan_status"]
    SUBGRADES = [g + str(i) for g in "ABCDEFG" for i in range(1, 6)]
    SUBGRADE_NUM = {g: i + 1 for i, g in enumerate(SUBGRADES)}
    X["sub_grade"] = X["sub_grade"].map(SUBGRADE_NUM)

    cat_cols = ["purpose", "home_ownership", "verification_status"]
    log_cols = ["annual_inc", "revol_bal"]
    since_cols = ["mths_since_last_delinq", "mths_since_last_record"]
    num_cols = [c for c in X.columns if c not in cat_cols + log_cols + since_cols]

    preprocess = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("log", Pipeline([("log", FunctionTransformer(np.log1p)), ("sc", StandardScaler())]), log_cols),
        ("since", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=120)), ("sc", StandardScaler())]), since_cols),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ], sparse_threshold=0)
    model = Pipeline([("prep", preprocess),
                      ("clf", HistGradientBoostingClassifier(learning_rate=0.1, max_depth=5, max_iter=400,
                                                             min_samples_leaf=50, random_state=42))])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model.fit(X_train, y_train)
    test_probability = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, test_probability)
    auc = roc_auc_score(y_test, test_probability)
    _sample = X_test.sample(min(1500, len(X_test)), random_state=42)
    _perm = permutation_importance(model, _sample, y_test.loc[_sample.index], scoring="roc_auc",
                                   n_repeats=3, random_state=42, n_jobs=1)
    importance = pd.Series(_perm.importances_mean, index=X.columns).sort_values().tail(10)
    # "typical value" for every field of the Try tab: median for numbers, most common for text
    defaults = {c: (X[c].mode()[0] if c in cat_cols else float(X[c].median())) for c in X.columns}

    # results copied from the modelling notebook (results_df)
    CMP = pd.DataFrame([
        ("HistGradientBoosting", 0.961, 0.838, 0.764), ("Gradient Boosting", 0.937, 0.755, 0.691),
        ("Stacking", 0.932, 0.756, 0.687), ("Random Forest", 0.927, 0.743, 0.675),
        ("SVM RBF", 0.915, 0.634, 0.638), ("KNN", 0.913, 0.722, 0.674),
        ("Logistic Regression", 0.857, 0.549, 0.549), ("SVM Linear", 0.857, 0.550, 0.551),
        ("Decision Tree", 0.854, 0.526, 0.556),
    ], columns=["Model", "Test AUC", "PR-AUC", "F1 at best thr."])

    def pct(mask):
        s = df[mask]
        return f"{s['loan_status'].mean():.0%}" if len(s) else "-"

    FINDINGS = [
        (pct(df.Grade.isin(["E", "F", "G"])), f"default for grades E-G, against {pct(df.Grade.isin(['A', 'B']))} for A-B"),
        (pct(df.term_months == max(TERMS)), f"default on {max(TERMS)}-month loans, against {pct(df.term_months == min(TERMS))} on {min(TERMS)}-month"),
        (pct(df.int_rate_pct >= 15), f"default at 15% interest or more, against {pct(df.int_rate_pct < 10)} under 10%"),
        (pct(df.dti > 20), f"default when DTI is above 20, against {pct(df.dti <= 10)} at 10 or below"),
    ]

    def _n(x):
        return f"{int(x):,}"

    def _iqr_outliers(c):
        q1, q3 = raw[c].quantile([0.25, 0.75])
        k = 1.5 * (q3 - q1)
        return int(((raw[c] < q1 - k) | (raw[c] > q3 + k)).sum())

    _missing = raw.isna().sum()
    _missing = _missing[_missing > 0].sort_values(ascending=False)
    _stray = {c: int((raw[c].astype(str) != raw[c].astype(str).str.strip()).sum()) for c in cat_cols + ["sub_grade"]}
    _variants = {c: raw[c].nunique() - raw[c].astype(str).str.strip().str.lower().nunique() for c in cat_cols + ["sub_grade"]}
    _clean_labels = " / ".join(f"{raw[c].nunique()}" for c in cat_cols + ["sub_grade"])

    # (check, columns, finding / action, detail, rows)
    DECISIONS = [
        ("Missing values", ", ".join(_missing.index) if len(_missing) else "all",
         f"{len(_missing)} columns have NaNs - filled inside the model" if len(_missing) else "None found - no imputation",
         (", ".join(f"{c}: {_n(v)}" for c, v in _missing.head(4).items()) + (" ..." if len(_missing) > 4 else "")) if len(_missing) else "0 NaNs in every column",
         _n(raw.isna().any(axis=1).sum())),
        ("Imputation rule", "emp_length and other numbers", "Median fill, then standardised",
         "mths_since_last_delinq and mths_since_last_record: constant 120 (no event on file)", "-"),
        ("Full-row duplicates", "all", "None found" if raw.duplicated().sum() == 0 else "Found - see rows",
         "duplicated() == 0" if raw.duplicated().sum() == 0 else "duplicated().sum()", _n(raw.duplicated().sum())),
        ("Category text consistency", ", ".join(cat_cols + ["sub_grade"]),
         "No variants found" if sum(_variants.values()) + sum(_stray.values()) == 0 else "Variants found - merge them",
         f"{_clean_labels} clean labels", _n(sum(_stray.values()) + sum(_variants.values()))),
    ]
    _RULES = [
        ("Loan amount <= 0", raw.loan_amnt <= 0), ("Annual income <= 0", raw.annual_inc <= 0),
        ("Interest rate out of 0-40%", ~raw.int_rate_pct.between(0, 40)), ("Negative DTI", raw.dti < 0),
        ("Negative revolving utilisation", raw.revol_util_pct < 0), ("Term not in {36, 60}", ~raw.term_months.isin([36, 60])),
        ("Target not in {0, 1}", ~raw.loan_status.isin([0, 1])),
        ("Employment length out of 0-10", raw.emp_length.notna() & ~raw.emp_length.between(0, 10)),
    ]
    for _label, _mask in _RULES:
        DECISIONS.append((f"Validation: {_label}", "-", "No invalid values" if _mask.sum() == 0 else "Rows flagged - review them",
                          "Domain rule check", _n(_mask.sum())))
    for _c, _act in (("annual_inc", "Retained (log1p in the model)"), ("revol_bal", "Retained (log1p in the model)"),
                     ("dti", "Retained (real values)"), ("loan_amnt", "Retained (real values)")):
        DECISIONS.append(("IQR outliers", _c, _act, "1.5 x IQR rule; large loans and incomes are plausible", _n(_iqr_outliers(_c))))
    DECISIONS += [
        ("Target balance", "loan_status", "Kept as the label, stratified split",
         f"0 = No Default, 1 = Default ({OVERALL_RATE:.1%} default)", _n(raw.loan_status.sum())),
        ("Dropped columns", "installment, pub_rec, addr_state", "Removed before modelling", "Not used by the final model", "-"),
        ("Sub-grade", "sub_grade", "A1...G5 mapped to 1...35", "Keeps the order from safest to riskiest", "-"),
        ("Categories", ", ".join(cat_cols), "One-hot encoded", "Models need numbers", "-"),
        ("Train / test split", "all rows", "80% train, 20% test", "Stratified, random_state=42", f"{_n(len(X_test))} test"),
    ]
    FEATURES = pd.DataFrame([
        ("sub_grade", "A1...G5 as 1...35", "Keeps the order from safest to riskiest"),
        ("annual_inc, revol_bal", "log1p then standardised", "Reduce skew"),
        ("mths_since_last_delinq, mths_since_last_record", "Missing filled with 120", "Missing usually means no such event on file"),
        ("purpose, home_ownership, verification_status", "One-hot encoding", "Model-ready matrix"),
        ("Grade, DTIBand, IncBand, RateBand, UtilBand, AmtBand", "Letter grade and value bands", "Used only for the Explore charts, never by the model"),
    ], columns=["Feature", "Definition", "Why"])

    # fixed colour limits so colours do not jump when a filter changes
    HEAT_MAX = 100 * df.groupby(["Grade", "term_months"]).loan_status.mean().max()
    TREE_MAX = float((df.groupby(["home_ownership", "verification_status"]).loan_status.mean() * 100).max())
    return SimpleNamespace(**locals())


# ============================================================
# 2. BANK CHURN: data + model (same steps as churn_dashboard.py)
# ============================================================
def build_churn():
    df = pd.read_csv(HERE / "churn_features_readable.csv")
    clusters = pd.read_csv(HERE / "churn_clusters.csv")
    profiles = pd.read_csv(HERE / "cluster_profiles.csv").sort_values("churn_rate", ascending=False)
    df = df.merge(clusters[["CustomerId", "Cluster", "ClusterName"]], on="CustomerId", how="left", validate="one_to_one")
    ml = pd.read_csv(HERE / "churn_model_ready.csv")
    log = pd.read_csv(HERE / "decision_log.csv").rename(
        columns={"issue": "Check", "columns": "Columns", "action": "Action", "reason": "Reason", "rows_affected": "Rows"})
    FEATURES = pd.DataFrame([
        ("AgeGroup, CreditBand, TenureGroup", "Binned Age, CreditScore, Tenure", "Churn is not linear in age (peaks at 51-60)"),
        ("HasBalance", "Balance > 0", "Half of customers hold zero balance"),
        ("BalanceSalaryRatio", "Balance / EstimatedSalary", "Relative financial commitment"),
        ("ProductsPerYear", "NumOfProducts / (Tenure+1)", "Cross-sell speed"),
        ("TenureAgeRatio, CreditScorePerAge, SalaryPerProduct", "Ratios", "Normalise by life stage"),
        ("IsSenior, MultiProduct, ActiveWithCard", "Binary flags (age 50+, 2+ products, active and card)", "Simple segments"),
        ("InactiveHighBalance", "Inactive and balance above median of non-zero", "Risky segment: money but no engagement"),
        ("Age_x_Active", "Age x IsActiveMember", "Interaction"),
        ("LogBalance, LogSalary", "log1p", "Reduce skew"),
        ("One-hot", "Geography, Gender, bands", "Model-ready matrix, 41 columns"),
    ], columns=["Feature", "Definition", "Why"])

    def pct(mask):
        s = df[mask]
        return f"{s.Exited.mean():.0%}"

    FINDINGS = [
        (pct((df.Age > 50) & (df.Age <= 60)), f"churn at age 51-60, against {pct(df.Age <= 30)} under 31"),
        (pct(df.Geography == "Germany"), f"churn in Germany, against {pct(df.Geography == 'France')} in France"),
        (pct(df.NumOfProducts >= 3), f"churn with 3-4 products, against {pct(df.NumOfProducts == 2)} with two"),
        (pct(df.IsActiveMember == 0), f"churn for inactive members, against {pct(df.IsActiveMember == 1)} for active"),
    ]

    # ---- model: HistGradientBoosting on the cleaned columns, scored on a held-out stratified test set
    RAW = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]
    CAT, LOGC = ["Geography", "Gender"], ["Balance", "EstimatedSalary"]

    def make_pre():
        return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                                  ("log", Pipeline([("log", FunctionTransformer(np.log1p)), ("sc", StandardScaler())]), LOGC),
                                  ("num", Pipeline([("sc", StandardScaler())]), [c for c in RAW if c not in CAT + LOGC])],
                                 sparse_threshold=0)

    HGB_PARAMS = {"learning_rate": 0.05, "max_depth": 3, "max_iter": 250, "min_samples_leaf": 30}
    X, y = df[RAW], df["Exited"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = Pipeline([("pre", make_pre()), ("clf", HistGradientBoostingClassifier(random_state=42, **HGB_PARAMS))]).fit(X_train, y_train)
    test_probability = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, test_probability)
    auc = roc_auc_score(y_test, test_probability)
    # default threshold: highest value that still catches >= 72% of churners (chosen on the training set by 5-fold CV)
    TARGET_RECALL = 0.72
    _cv = cross_val_predict(model, X_train, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
    _p, _r, _t = precision_recall_curve(y_train, _cv)
    THR = round(float(max(_t[_r[:-1] >= TARGET_RECALL])), 3)
    _pi = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=5, random_state=42, n_jobs=1)
    importance = pd.Series(_pi.importances_mean, index=RAW).sort_values().tail(10)
    defaults = {c: (X[c].mode()[0] if c in CAT else float(X[c].median())) for c in RAW}

    # the same two models on raw vs engineered columns (same train/test rows)
    _Xe = ml.drop(columns="Exited")

    def _auc(est, A):
        return round(roc_auc_score(y_test, est.fit(A.loc[X_train.index], y_train).predict_proba(A.loc[X_test.index])[:, 1]), 3)

    CMP = pd.DataFrame([
        ("Logistic regression",
         _auc(Pipeline([("pre", make_pre()), ("clf", LogisticRegression(max_iter=2000))]), X),
         _auc(Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))]), _Xe)),
        ("HistGradientBoosting", round(auc, 3), _auc(HistGradientBoostingClassifier(random_state=42, **HGB_PARAMS), _Xe)),
    ], columns=["Model", "Raw columns", "Engineered"])

    # ---- customer segments (K-Means, k=5): built once, they do not depend on the Explore filters
    seg = df.groupby("ClusterName").Exited.agg(["size", "sum"]).reindex(profiles.segment)
    seg["rate"] = 100 * seg["sum"] / seg["size"]
    seg["cust_share"] = 100 * seg["size"] / len(df)
    seg["churn_share"] = 100 * seg["sum"] / df.Exited.sum()
    _feat = df[["Age", "Balance", "NumOfProducts", "IsActiveMember"]]
    _pca = PCA(n_components=2, random_state=42).fit(StandardScaler().fit_transform(_feat))
    _P = _pca.transform(StandardScaler().fit_transform(_feat))
    pc = pd.DataFrame({"PC1": _P[:, 0], "PC2": _P[:, 1], "Segment": df.ClusterName.values, "Cluster": df.Cluster.values})
    SEG_COLORS = {"Seniors": "#2f6fb0", "Inactive, high balance": "#d9622b", "Inactive, low balance": "#2a9d8f",
                  "Active, high balance": "#8e5ea2", "Active, low balance": "#e0a526"}
    seg_pca = px.scatter(pc.sample(2500, random_state=2), x="PC1", y="PC2", color="Segment", color_discrete_map=SEG_COLORS,
                         category_orders={"Segment": list(profiles.segment)}, opacity=0.6,
                         labels={"PC1": f"PC1 ({_pca.explained_variance_ratio_[0]:.0%} of variance)",
                                 "PC2": f"PC2 ({_pca.explained_variance_ratio_[1]:.0%} of variance)"})
    _cen = pc.groupby(["Cluster", "Segment"]).agg(PC1=("PC1", "mean"), PC2=("PC2", "mean")).reset_index()
    seg_pca.add_trace(go.Scatter(x=_cen.PC1, y=_cen.PC2, mode="markers+text", text=_cen.Cluster.astype(str), name="Cluster centre",
                                 marker={"size": 24, "color": "white", "line": {"color": DARK, "width": 2}},
                                 textfont={"color": DARK, "size": 12}, customdata=_cen.Segment,
                                 hovertemplate="Cluster %{text}: %{customdata} (centre)<extra></extra>"))
    seg_rate = px.bar(x=seg.rate.round(1), y=seg.index, orientation="h", color_discrete_sequence=[RED],
                      labels={"x": "Churn rate (%)", "y": ""}, custom_data=[seg["size"]])
    seg_rate.update_traces(hovertemplate="%{x}% churn (n=%{customdata[0]:,})<extra></extra>")
    seg_rate.update_yaxes(autorange="reversed")
    seg_rate.add_vline(x=100 * df.Exited.mean(), line_dash="dash", line_color=MUTED, line_width=1)
    seg_share = go.Figure([go.Bar(name="Customers", y=seg.index, x=seg.cust_share.round(1), orientation="h", marker_color=TEAL_RET),
                           go.Bar(name="Churners", y=seg.index, x=seg.churn_share.round(1), orientation="h", marker_color=RED)])
    seg_share.update_layout(barmode="group", xaxis_title="Share of total (%)")
    seg_share.update_yaxes(autorange="reversed")
    SEG_TABLE = pd.DataFrame({
        "Segment": profiles.segment.values,
        "Customers": [f"{int(n):,} ({s:.0%})" for n, s in zip(profiles.customers, profiles.share)],
        "Avg age": profiles.Age.round(0).astype(int).values,
        "Avg balance": [f"{b:,.0f} EUR" for b in profiles.Balance],
        "Products": profiles.NumOfProducts.round(1).values,
        "Active": [f"{a:.0%}" for a in profiles.IsActiveMember],
        "In Germany": [f"{g:.0%}" for g in profiles.Germany],
        "Churn": [f"{c:.1%}" for c in profiles.churn_rate]})
    PCA_VAR = _pca.explained_variance_ratio_.sum()
    return SimpleNamespace(**locals())


L = build_loan()
C = build_churn()
LOAN_SUB = f"{len(L.df):,} Lending Club loans. {L.OVERALL_RATE:.1%} defaulted. Cleaned in loan_EDA_final.ipynb."
CHURN_SUB = f"{len(C.df):,} customers across France, Germany and Spain. {C.df.Exited.mean():.1%} left the bank."

# ============================================================
# 3. LAYOUT: OVERVIEW
# ============================================================
def overview_card(title, sub, stats, findings):
    big = dbc.Row([dbc.Col([html.Div(v, style={"fontSize": "40px", "fontWeight": "800", "color": c, "lineHeight": "1.1"}),
                            html.Div(lab, style={"fontSize": "12px", "color": MUTED})]) for v, lab, c in stats])
    lines = [html.Div([html.Span(b, style={"color": RED, "fontWeight": "800", "fontSize": "17px", "marginRight": "10px"}),
                       html.Span(t, style={"color": MUTED, "fontSize": "13px"})], className="mb-2") for b, t in findings]
    return html.Div([html.H4(title, style={"fontWeight": "800", "fontSize": "20px"}), html.P(sub, style=SUB), big,
                     html.Div(lines, style={"marginTop": "18px"})], style=PANEL)


_SIDE = [
    ("Question", "Which loans will default?", "Which customers will leave the bank?"),
    ("Data", "Lending Club loans", "Bank customers in France, Germany and Spain"),
    ("Records", f"{len(L.df):,}", f"{len(C.df):,}"),
    ("Share with the bad outcome", f"{L.OVERALL_RATE:.1%}", f"{C.df.Exited.mean():.1%}"),
    ("Model", "HistGradientBoosting", "HistGradientBoosting"),
    ("Held-out test set", f"{len(L.y_test):,}", f"{len(C.y_test):,}"),
    ("Test ROC-AUC", f"{L.auc:.3f}", f"{C.auc:.3f}"),
    ("Strongest single driver", L.importance.index[-1], C.importance.index[-1]),
    ("Extra analysis", f"{len(L.CMP)} models compared on the same split", "K-Means segments + engineered features"),
]
overview_tab = html.Div([
    html.P("Two classification projects, one dashboard. Both predict a rare bad outcome from customer data with the same method: "
           "clean, explore, then fit a gradient-boosting model and score it on held-out rows. Open a project tab above to dig in.",
           style={"color": MUTED, "fontSize": "14px", "maxWidth": "760px"}),
    dbc.Row([
        dbc.Col(overview_card("Loan default", "Lending Club loans, cleaned in loan_EDA_final.ipynb",
                              [(f"{len(L.df):,}", "records", DARK), (f"{L.OVERALL_RATE:.1%}", "defaulted", RED), (f"{L.auc:.3f}", "test ROC-AUC", BLUE)],
                              L.FINDINGS), lg=6, className="mb-3"),
        dbc.Col(overview_card("Bank customer churn", "Bank customers, cleaned and segmented in the churn notebooks",
                              [(f"{len(C.df):,}", "records", DARK), (f"{C.df.Exited.mean():.1%}", "churned", RED), (f"{C.auc:.3f}", "test ROC-AUC", BLUE)],
                              C.FINDINGS), lg=6, className="mb-3"),
    ]),
    html.Div([html.H5("Side by side", style=H5), html.P("Computed from the same data and models used in the two project tabs", style=SUB),
              dbc.Table([html.Thead(html.Tr([html.Th(""), html.Th("Loan default", style={"color": MUTED}), html.Th("Bank churn", style={"color": MUTED})])),
                         html.Tbody([html.Tr([html.Td(a, style={"fontWeight": "700"}), html.Td(b), html.Td(c)]) for a, b, c in _SIDE])],
                        hover=True, size="sm", responsive=True)], style=PANEL),
])

# ============================================================
# 4. LAYOUT: LOAN DEFAULT
# ============================================================
RATE_MIN, RATE_MAX = int(np.floor(L.df.int_rate_pct.min())), int(np.ceil(L.df.int_rate_pct.max()))


def lp(title, sub, key, h=315):
    return dbc.Col(chart_panel(title, sub, "l-" + key, h), lg=4, className="mb-3")


loan_explore = html.Div([
    dbc.Row([dbc.Col(finding_card(b, t), lg=3, sm=6, className="mb-3") for b, t in L.FINDINGS]),
    html.Div(dbc.Row([
        dd("Loan purpose", "l-purpose", [{"label": "All purposes", "value": "All"}] + [{"label": p.replace("_", " ").title(), "value": p} for p in sorted(L.df.purpose.unique())], 3),
        dd("Term", "l-term", [{"label": "All terms", "value": "All"}] + [{"label": f"{t} months", "value": int(t)} for t in L.TERMS], 3),
        dd("Home ownership", "l-home", [{"label": "All", "value": "All"}] + [{"label": h.title(), "value": h} for h in sorted(L.df.home_ownership.unique())], 3),
        dbc.Col([html.Label("Minimum interest rate (%)", className="fw-bold mb-2"),
                 dcc.Slider(id="l-minrate", min=RATE_MIN, max=RATE_MAX, step=1, value=RATE_MIN,
                            marks={i: str(i) for i in range(RATE_MIN, RATE_MAX + 1, 5)}, tooltip={"placement": "bottom"})], md=3),
    ], align="center"), style={**PANEL, "marginBottom": "18px"}),
    dbc.Row([dbc.Col(metric_card("Loans", "l-n-kpi"), lg=True, sm=6, className="mb-3"),
             dbc.Col(metric_card("Default rate", "l-def-kpi", RED), lg=True, sm=6, className="mb-3"),
             dbc.Col(metric_card("Defaulted", "l-dn-kpi", PURPLE), lg=True, sm=6, className="mb-3"),
             dbc.Col(metric_card("Average loan", "l-amt-kpi", TEAL), lg=True, sm=6, className="mb-3"),
             dbc.Col(metric_card("Average interest rate", "l-rate-kpi", ORANGE), lg=True, sm=6, className="mb-3")]),
    dbc.Row([lp("Outcome split", "Share of the loans in view that defaulted", "donut"),
             lp("Default rate by grade", "A = safest, G = riskiest. Dashed line is the overall rate", "grade-line"),
             lp("Default rate by term", "Short against long loans", "term-bar")]),
    dbc.Row([lp("Default rate by purpose", "Share of loans that defaulted in each purpose", "purpose-bar"),
             lp("Default rate by grade and term", "Darker means higher. Cells under 30 loans are hidden", "heat"),
             lp("Default rate by DTI", "Debt-to-income band. Dashed line is the overall rate", "dti-line")]),
    dbc.Row([lp("Loans by amount", "Stacked area of loans per amount band, by outcome", "amt-area"),
             lp("Default rate by employment length", "Years in the current job. Dashed line is the overall rate", "emp-line"),
             lp("Default rate by income band", "Bubble size is the number of loans", "inc-bubble")]),
    dbc.Row([lp("Default rate by interest rate", "Each bar is an interest-rate band", "rate-bar"),
             lp("Default rate by revolving utilisation", "Share of the revolving credit line in use", "util-line"),
             lp("Interest rate vs. DTI", "Each dot is a loan (up to 1,500 shown)", "scatter")]),
    dbc.Row([dbc.Col(chart_panel("Loans by home ownership and verification", "Tile size is loans, colour is default rate", "l-treemap", h=300), className="mb-3")]),
    html.P("Rates for groups under 30 loans are noisy. Filters apply to every chart and number above.", style=SUB),
])


def predict_tab(p, ns, thr, intro, cmp_title, cmp_frame):
    return html.Div([
        html.Div(dbc.Row([
            dbc.Col([html.H5("Decision threshold", className="fw-bold mb-1"), html.P(intro, style={"fontSize": "13px", "color": MUTED})], lg=5),
            dbc.Col(dcc.Slider(id=p + "thr", min=0.1, max=0.9, step=0.005, value=thr,
                               marks={0.1: "0.1", 0.3: "0.3", 0.5: "0.5", 0.7: "0.7", 0.9: "0.9"},
                               tooltip={"placement": "bottom", "always_visible": True}), lg=7, className="pt-3"),
        ], align="center"), style={**PANEL, "marginBottom": "18px"}),
        dbc.Row([dbc.Col(metric_card("Accuracy", p + "acc-kpi"), lg=3, sm=6, className="mb-3"),
                 dbc.Col(metric_card("Precision", p + "prec-kpi", TEAL), lg=3, sm=6, className="mb-3"),
                 dbc.Col(metric_card("Recall", p + "rec-kpi", ORANGE), lg=3, sm=6, className="mb-3"),
                 dbc.Col(metric_card("F1", p + "f1-kpi", RED), lg=3, sm=6, className="mb-3")]),
        dbc.Row([dbc.Col(chart_panel("Confusion matrix", "Actual (rows) against predicted (columns)", p + "cm"), lg=4, className="mb-3"),
                 dbc.Col(chart_panel("ROC curve", f"ROC-AUC {ns.auc:.3f} (0.5 = random)", p + "roc"), lg=4, className="mb-3"),
                 dbc.Col(chart_panel("What the model relies on", "Permutation importance (drop in ROC-AUC)", p + "imp"), lg=4, className="mb-3")]),
        dbc.Row([dbc.Col(chart_panel("Predicted probabilities", "Test-set rows per probability bin, by actual outcome. Dashed line is the threshold", p + "prob"), lg=6, className="mb-3"),
                 dbc.Col(table_panel(cmp_title, "Results on the same test split", cmp_frame), lg=6, className="mb-3")]),
    ])


loan_predict = predict_tab(
    "l-", L, 0.25,
    f"HistGradientBoosting on the cleaned loan data, scored on {len(L.y_test):,} held-out loans. "
    "Lower the threshold to catch more defaults and accept more false alarms.",
    "Model comparison", L.CMP)

LOAN_TRY_COLS = list(L.X.columns)
_ld = L.defaults
loan_try = html.Div([
    html.P("Describe a loan and the model gives its chance of default. Every field starts at the typical value in the data. "
           "The verdict uses the decision threshold from the Predict tab.", style={"color": MUTED, "fontSize": "14px"}),
    dbc.Row([
        dbc.Col(html.Div([
            html.H5("The loan", style=H5),
            dbc.Row([field("Loan amount ($)", num_in("lt-loan_amnt", round(_ld["loan_amnt"]), 500, 500)),
                     field("Term", sel("lt-term_months", [{"label": f"{t} months", "value": int(t)} for t in L.TERMS], int(_ld["term_months"]))),
                     field("Interest rate (%)", num_in("lt-int_rate_pct", round(_ld["int_rate_pct"], 2), 0.25, 0)),
                     field("Sub-grade (A1 safest ... G5 riskiest)", sel("lt-sub_grade", [{"label": s, "value": s} for s in L.SUBGRADES], L.SUBGRADES[int(round(_ld["sub_grade"])) - 1])),
                     field("Purpose", sel("lt-purpose", [{"label": p.replace("_", " ").title(), "value": p} for p in sorted(L.df.purpose.unique())], _ld["purpose"]), md=6)]),
            html.H5("The borrower", style={**H5, "marginTop": "8px"}),
            dbc.Row([field("Annual income ($)", num_in("lt-annual_inc", round(_ld["annual_inc"]), 1000, 0)),
                     field("Debt-to-income (DTI)", num_in("lt-dti", round(_ld["dti"], 1), 0.5, 0)),
                     field("Employment length (years)", num_in("lt-emp_length", round(_ld["emp_length"]), 1, 0, 10)),
                     field("Home ownership", sel("lt-home_ownership", [{"label": h.title(), "value": h} for h in sorted(L.df.home_ownership.unique())], _ld["home_ownership"])),
                     field("Income verification", sel("lt-verification_status", [{"label": v, "value": v} for v in sorted(L.df.verification_status.unique())], _ld["verification_status"]), md=6)]),
            html.H5("Credit history", style={**H5, "marginTop": "8px"}),
            dbc.Row([field("Credit history (years)", num_in("lt-credit_history_years", round(_ld["credit_history_years"]), 1, 0)),
                     field("Open accounts", num_in("lt-open_acc", round(_ld["open_acc"]), 1, 0)),
                     field("Total accounts", num_in("lt-total_acc", round(_ld["total_acc"]), 1, 0)),
                     field("Revolving balance ($)", num_in("lt-revol_bal", round(_ld["revol_bal"]), 500, 0)),
                     field("Revolving utilisation (%)", num_in("lt-revol_util_pct", round(_ld["revol_util_pct"], 1), 1, 0)),
                     field("Inquiries, last 6 months", num_in("lt-inq_last_6mths", round(_ld["inq_last_6mths"]), 1, 0)),
                     field("Delinquencies, last 2 years", num_in("lt-delinq_2yrs", round(_ld["delinq_2yrs"]), 1, 0)),
                     field("Bankruptcies on record", num_in("lt-pub_rec_bankruptcies", round(_ld["pub_rec_bankruptcies"]), 1, 0)),
                     field("Any past delinquency on file?", yes_no("lt-has_delinq", _ld["has_delinq"])),
                     field("...months since the last one", num_in("lt-mths_since_last_delinq", round(_ld["mths_since_last_delinq"]), 1, 0)),
                     field("Any public record on file?", yes_no("lt-has_record", _ld["has_record"])),
                     field("...months since the last one", num_in("lt-mths_since_last_record", round(_ld["mths_since_last_record"]), 1, 0))]),
        ], style=PANEL), lg=8, className="mb-3"),
        dbc.Col(result_card("Updates as you change any value. Probability that this loan defaults.", "lt-prob", "lt-verdict", "lt-gauge", "lt-note"), lg=4, className="mb-3"),
    ]),
])

loan_prep = html.Div([
    html.Div(html.Div([html.H5("Cleaning decisions", style=H5), html.P("Every check, what it found and what was done", style=SUB),
                       decisions_table(L.DECISIONS)], style=PANEL), style={"marginBottom": "18px"}),
    table_panel("Features and encodings", "No feature uses loan_status. Dropped installment, pub_rec and addr_state.", L.FEATURES),
])

loan_tab = html.Div([
    section_head("Loan default", LOAN_SUB),
    tabs("loan-tabs", "explore", [tab("Explore", "explore", loan_explore), tab("Predict default", "predict", loan_predict),
                                  tab("Try a loan", "try", loan_try), tab("Data preparation", "prep", loan_prep)]),
])

# ============================================================
# 5. LAYOUT: BANK CHURN
# ============================================================
def cp(title, sub, key, h=315):
    return dbc.Col(chart_panel(title, sub, "c-" + key, h), lg=4, className="mb-3")


churn_explore = html.Div([
    dbc.Row([dbc.Col(finding_card(b, t), lg=3, sm=6, className="mb-3") for b, t in C.FINDINGS]),
    html.Div(dbc.Row([
        dd("Country", "c-geo", [{"label": "All countries", "value": "All"}] + [{"label": g, "value": g} for g in sorted(C.df.Geography.unique())], 2),
        dd("Gender", "c-sex", [{"label": "All", "value": "All"}, {"label": "Female", "value": "Female"}, {"label": "Male", "value": "Male"}], 2),
        dd("Membership", "c-mem", [{"label": "All", "value": "All"}, {"label": "Active", "value": 1}, {"label": "Inactive", "value": 0}], 2),
        dd("Segment", "c-seg", [{"label": "All segments", "value": "All"}] + [{"label": n, "value": n} for n in C.profiles.segment], 3),
        dbc.Col([html.Label("Minimum age", className="fw-bold mb-2"),
                 dcc.Slider(id="c-age", min=18, max=70, step=1, value=18, marks={i: str(i) for i in range(20, 71, 10)},
                            tooltip={"placement": "bottom"})], md=3),
    ], align="center"), style={**PANEL, "marginBottom": "18px"}),
    dbc.Row([dbc.Col(metric_card("Customers", "c-n-kpi"), lg=True, sm=6, className="mb-3"),
             dbc.Col(metric_card("Churn rate", "c-churn-kpi", RED), lg=True, sm=6, className="mb-3"),
             dbc.Col(metric_card("Churned", "c-chn-kpi", PURPLE), lg=True, sm=6, className="mb-3"),
             dbc.Col(metric_card("Average balance", "c-bal-kpi", TEAL), lg=True, sm=6, className="mb-3"),
             dbc.Col(metric_card("Active members", "c-act-kpi", ORANGE), lg=True, sm=6, className="mb-3")]),
    dbc.Row([cp("Outcome split", "Share of the customers in view who left", "donut"),
             cp("Churn rate by age group", "Climbs to 56% at age 51-60. Dashed line is the overall rate", "age-line"),
             cp("Churn rate by number of products", "One product: 28%. Two: 8%. Three or four: 83% and 100%", "prod-bar")]),
    dbc.Row([cp("Churn rate by country", "Germany is double France and Spain", "geo-bar"),
             cp("Churn rate by age group and activity", "Inactive customers over 50 leave 82-86% of the time. Darker means higher", "heat"),
             cp("Customers by balance", "Stacked area of customers per 25,000 EUR bucket", "bal-area")]),
    dbc.Row([cp("Churn rate by tenure", "Flat across 0-10 years, so tenure explains little. Dashed line is the overall rate", "ten-line"),
             cp("Churn rate by credit score band", "Bubble size is the number of customers. Poor under 580, Fair 580-669, Good 670-739, V.good 740-799, Excel. 800+", "cred-bubble"),
             cp("Age vs. balance", "Each dot is a customer (up to 1,500 shown). Most churners are aged 40-65", "scatter")]),
    dbc.Row([dbc.Col(chart_panel("Customers by country and gender", "Tile size is customers, colour is churn rate. Women churn more in every country", "c-treemap", h=300), className="mb-3")]),
    html.P("Rates for groups under 30 customers are noisy. Filters apply to every chart and number above.", style=SUB),
])

churn_segments = html.Div([
    html.P("Five customer segments found with K-Means on age, balance, number of products and activity. Churn was not used to build them, "
           "only to check them afterwards. Figures cover all customers and ignore the Explore filters.", style={"color": MUTED, "fontSize": "13px"}),
    dbc.Row([dbc.Col(finding_card(f"{r:.1f}%", f"churn: {n} ({int(c):,} customers)"), lg=True, sm=6, className="mb-3")
             for n, r, c in zip(C.seg.index, C.seg.rate, C.seg["size"])]),
    dbc.Row([dbc.Col(static_panel("Churn rate by segment", "Dashed line is the overall rate", C.seg_rate), lg=6, className="mb-3"),
             dbc.Col(static_panel("Share of customers and of churners", "A segment whose churner share exceeds its customer share loses more than its weight", C.seg_share), lg=6, className="mb-3")]),
    html.Div([html.H5("The clusters in 2D", style=H5),
              html.P(f"Each dot is a customer (2,500 of {len(C.df):,} shown), placed by squeezing the four clustering features (age, balance, products, activity) "
                     f"into two axes that keep {C.PCA_VAR:.0%} of the variance. Numbered circles are cluster centres. Overlap at the borders is expected: "
                     "the segments are useful groupings, not sharply separate islands.", style=SUB),
              dcc.Graph(figure=fmt(C.seg_pca), style={"height": "420px"}, config={"displayModeBar": False})],
             style={**PANEL, "marginBottom": "16px"}),
    table_panel("Segment profiles", "Averages per segment, highest churn first", C.SEG_TABLE),
])

churn_predict = predict_tab(
    "c-", C, C.THR,
    f"HistGradientBoosting on the cleaned columns, scored on {len(C.y_test):,} held-out customers. Starts at {C.THR} "
    f"(catches ~{C.TARGET_RECALL:.0%} of churners). Lower the threshold to catch more churners and accept more false alarms.",
    "Engineered features help simple models", C.CMP)

_cd = C.defaults
churn_try = html.Div([
    html.P("Describe a customer and the model gives its chance of leaving. Every field starts at the typical value in the data. "
           "The verdict uses the decision threshold from the Predict tab.", style={"color": MUTED, "fontSize": "14px"}),
    dbc.Row([
        dbc.Col(html.Div([
            html.H5("Who the customer is", style=H5),
            dbc.Row([field("Age", num_in("ct-Age", round(_cd["Age"]), 1, 18, 100)),
                     field("Gender", sel("ct-Gender", [{"label": g, "value": g} for g in ["Female", "Male"]], _cd["Gender"])),
                     field("Country", sel("ct-Geography", [{"label": g, "value": g} for g in sorted(C.df.Geography.unique())], _cd["Geography"])),
                     field("Estimated salary (EUR)", num_in("ct-EstimatedSalary", round(_cd["EstimatedSalary"]), 1000, 0))]),
            html.H5("Their relationship with the bank", style={**H5, "marginTop": "8px"}),
            dbc.Row([field("Credit score", num_in("ct-CreditScore", round(_cd["CreditScore"]), 1, 300, 900)),
                     field("Tenure (years)", num_in("ct-Tenure", round(_cd["Tenure"]), 1, 0, 10)),
                     field("Balance (EUR)", num_in("ct-Balance", round(_cd["Balance"]), 1000, 0)),
                     field("Number of products", sel("ct-NumOfProducts", [{"label": str(i), "value": i} for i in (1, 2, 3, 4)], int(_cd["NumOfProducts"]))),
                     field("Has a credit card?", yes_no("ct-HasCrCard", _cd["HasCrCard"])),
                     field("Active member?", yes_no("ct-IsActiveMember", _cd["IsActiveMember"]))]),
        ], style=PANEL), lg=8, className="mb-3"),
        dbc.Col(result_card("Updates as you change any value. Probability that this customer leaves.", "ct-prob", "ct-verdict", "ct-gauge", "ct-note"), lg=4, className="mb-3"),
    ]),
])

churn_prep = html.Div([
    html.Div(table_panel("Cleaning decisions", "Every check, what it found and what was done", C.log), style={"marginBottom": "18px"}),
    table_panel("Engineered features", "No feature uses Exited. Dropped RowNumber and Surname (index and personal name).", C.FEATURES),
])

churn_tab = html.Div([
    section_head("Bank customer churn", CHURN_SUB),
    tabs("churn-tabs", "explore", [tab("Explore", "explore", churn_explore), tab("Segments", "segments", churn_segments),
                                   tab("Predict churn", "predict", churn_predict), tab("Try a customer", "try", churn_try),
                                   tab("Data preparation", "prep", churn_prep)]),
])

# ============================================================
# 6. APP SHELL
# ============================================================
app = Dash(__name__, external_stylesheets=[dbc.themes.FLATLY])
app.title = "Loan default and bank churn | Dashboard"
app.layout = html.Div(dbc.Container([
    html.Div([html.Div("ANALYTICS LAB  /  CLASSIFICATION", style={"fontSize": "12px", "letterSpacing": "2px", "color": "#bcd0ff", "fontWeight": "700"}),
              html.H1("Loan default and bank churn", style={"fontWeight": "800", "fontSize": "36px"}),
              html.P(f"{len(L.df):,} loans ({L.OVERALL_RATE:.1%} defaulted) and {len(C.df):,} bank customers ({C.df.Exited.mean():.1%} left).",
                     style={"color": "#d6e1f5"})], style=HERO),
    tabs("top-tabs", "overview", [tab("Overview", "overview", overview_tab), tab("Loan default", "loan", loan_tab), tab("Bank churn", "churn", churn_tab)]),
    html.P("Lending Club loan data and bank customer data (France, Germany, Spain). Models: HistGradientBoosting.",
           style={"color": "#94a3b8", "textAlign": "center", "fontSize": "12px", "marginTop": "22px"}),
], fluid=True, style={"maxWidth": "1260px"}), style={"background": "#f4f7fc", "minHeight": "100vh", "padding": "26px 12px"})


# ============================================================
# 7. CALLBACKS: LOAN
# ============================================================
LOAN_EXPLORE_FIGS = ["donut", "grade-line", "term-bar", "purpose-bar", "heat", "amt-area",
                     "dti-line", "emp-line", "inc-bubble", "rate-bar", "util-line", "scatter", "treemap"]


@app.callback(
    [Output("l-" + k, "children") for k in ("n-kpi", "def-kpi", "dn-kpi", "amt-kpi", "rate-kpi")]
    + [Output("l-" + k, "figure") for k in LOAN_EXPLORE_FIGS],
    Input("l-purpose", "value"), Input("l-term", "value"), Input("l-home", "value"), Input("l-minrate", "value"))
def loan_explore_cb(purpose, term, home, min_rate):
    df = L.df
    f = df[df.int_rate_pct >= min_rate]
    if purpose != "All": f = f[f.purpose == purpose]
    if term != "All": f = f[f.term_months == term]
    if home != "All": f = f[f.home_ownership == home]
    n = len(f)
    if n == 0:
        return ("0", "-", "0", "-", "-", *[fmt(go.Figure()) for _ in LOAN_EXPLORE_FIGS])
    defaulted = int(f.loan_status.sum())
    overall = round(100 * f.loan_status.mean(), 1)

    def rates(key, order):
        g = f.groupby(key, observed=False).loan_status.agg(["mean", "size"]).reindex(order)
        return (g["mean"] * 100).round(1).fillna(0), g["size"].fillna(0).astype(int)

    def line(key, order, xtitle):
        r, c = rates(key, order)
        fig = go.Figure(go.Scatter(x=[str(o) for o in order], y=r.values, mode="lines+markers",
                                   line={"color": RED, "width": 3}, marker={"size": 10, "line": {"color": "#fff", "width": 2}},
                                   customdata=c.values, hovertemplate="%{y}% default (n=%{customdata:,})<extra></extra>"))
        fig.add_hline(y=overall, line_dash="dash", line_color=MUTED, line_width=1)
        fig.update_yaxes(title="Default rate (%)", rangemode="tozero")
        fig.update_xaxes(title=xtitle, type="category")
        return fmt(fig)

    donut = go.Figure(go.Pie(labels=["No Default", "Default"], values=[n - defaulted, defaulted], hole=0.68, sort=False,
                             direction="clockwise", marker={"colors": [TEAL_RET, RED], "line": {"color": "#fff", "width": 3}},
                             textinfo="none", hovertemplate="%{label}: %{value:,} loans<extra></extra>"))
    donut.add_annotation(text=f"<b>{overall}%</b><br>Default", showarrow=False, font={"size": 22})

    grade_line = line("Grade", L.GRADES, "Grade")
    dti_line = line("DTIBand", L.DTI_ORDER, "Debt-to-income (DTI)")
    emp_line = line("emp_length", list(range(11)), "Employment length (years)")
    util_line = line("UtilBand", L.UTIL_ORDER, "Revolving utilisation")

    r, c = rates("TermLabel", L.TERM_LABELS)
    term_bar = px.bar(x=L.TERM_LABELS, y=r.values, color_discrete_sequence=[RED], labels={"x": "", "y": "Default rate (%)"}, custom_data=[c.values])
    term_bar.update_traces(hovertemplate="%{y}% default (n=%{customdata[0]:,})<extra></extra>")

    r, c = rates("purpose", L.PURPOSES)
    purpose_bar = px.bar(y=[p.replace("_", " ").title() for p in L.PURPOSES], x=r.values, orientation="h",
                         color_discrete_sequence=[RED], labels={"x": "Default rate (%)", "y": ""}, custom_data=[c.values])
    purpose_bar.update_traces(hovertemplate="%{x}% default (n=%{customdata[0]:,})<extra></extra>")

    z, txt = [], []
    for g in L.GRADES:
        zr, tr = [], []
        for t in L.TERMS:
            m = f[(f.Grade == g) & (f.term_months == t)]
            if len(m) < 30:
                zr.append(None); tr.append("n<30" if len(m) else "-")
            else:
                zr.append(round(m.loan_status.mean() * 100, 1)); tr.append(f"{m.loan_status.mean() * 100:.1f}%<br>n={len(m):,}")
        z.append(zr); txt.append(tr)
    heat = go.Figure(go.Heatmap(z=z, x=L.TERM_LABELS, y=L.GRADES, text=txt, texttemplate="%{text}", zmin=0, zmax=L.HEAT_MAX,
                                showscale=False, xgap=3, ygap=3, colorscale=[[0, "#fdf1ea"], [1, RED_DARK]],
                                hovertemplate="Grade %{y}, %{x}: %{z}% default<extra></extra>"))
    heat.update_yaxes(autorange="reversed")

    ct = pd.crosstab(f.AmtBand, f.result).reindex(index=L.AMT_ORDER, columns=["No Default", "Default"]).fillna(0)
    area = go.Figure()
    for name, color, fill in (("No Default", TEAL_RET, "rgba(47,111,176,.55)"), ("Default", RED, "rgba(239,112,121,.65)")):
        area.add_trace(go.Scatter(x=L.AMT_ORDER, y=ct[name].values, name=name, mode="lines+markers", stackgroup="one",
                                  line={"color": color, "width": 2, "shape": "spline"}, fillcolor=fill))
    area.update_xaxes(title="Loan amount ($)"); area.update_yaxes(title="Loans")

    r, c = rates("IncBand", L.INC_ORDER)
    cn = c.values
    bubble = go.Figure(go.Scatter(x=L.INC_ORDER, y=r.values, mode="markers",
                                  marker={"size": cn, "sizemode": "area", "sizeref": 2 * max(cn.max(), 1) / (55 ** 2),
                                          "color": "rgba(239,112,121,.55)", "line": {"color": RED, "width": 1.5}},
                                  customdata=cn, hovertemplate="%{x}: %{y}% default (n=%{customdata:,})<extra></extra>"))
    bubble.update_yaxes(title="Default rate (%)", rangemode="tozero"); bubble.update_xaxes(type="category", title="Annual income")

    r, c = rates("RateBand", L.RATE_ORDER)
    rate_bar = px.bar(x=L.RATE_ORDER, y=r.values, color_discrete_sequence=[RED], labels={"x": "Interest rate", "y": "Default rate (%)"}, custom_data=[c.values])
    rate_bar.update_traces(hovertemplate="%{y}% default (n=%{customdata[0]:,})<extra></extra>")

    step = max(1, n // 1500)
    sc = f.iloc[::step].sort_values("loan_status")
    sc_fig = px.scatter(sc, x="int_rate_pct", y="dti", color="result", color_discrete_map={"No Default": TEAL_RET, "Default": RED},
                        category_orders={"result": ["No Default", "Default"]}, hover_data=["purpose", "sub_grade"],
                        labels={"int_rate_pct": "Interest rate (%)", "dti": "Debt-to-income (DTI)", "result": ""})

    tg = f.groupby(["home_ownership", "verification_status"]).loan_status.agg(["sum", "size"]).reset_index()
    ids, labels, parents, values, rate_, text = ["all"], ["All loans"], [""], [0], [overall], [""]
    for h, hdf in tg.groupby("home_ownership"):
        hid = f"h-{h}"
        ids.append(hid); labels.append(h.title()); parents.append("all"); values.append(0)
        rate_.append(round(100 * hdf["sum"].sum() / hdf["size"].sum(), 1)); text.append("")
        for _, row in hdf.iterrows():
            ids.append(f"{hid}-{row.verification_status}"); labels.append(str(row.verification_status)); parents.append(hid)
            values.append(int(row["size"])); rate_.append(round(100 * row["sum"] / row["size"], 1))
            text.append(f"<b>{100 * row['sum'] / row['size']:.1f}% default</b><br>{row.verification_status}<br>{int(row['size']):,} loans")
    tree = go.Figure(go.Treemap(ids=ids, labels=labels, parents=parents, values=values, branchvalues="remainder",
                                customdata=rate_, text=text, textinfo="text",
                                marker={"colors": rate_, "colorscale": [[0, "#fbe9df"], [1, RED_DARK]], "cmin": 0, "cmax": L.TREE_MAX,
                                        "line": {"width": 2, "color": "#ffffff"}, "showscale": False},
                                root_color="#ffffff", pathbar={"visible": False}, textfont={"size": 14},
                                hovertemplate="%{label}: %{customdata:.1f}% default, %{value:,} loans<extra></extra>"))

    return (f"{n:,}", f"{overall}%", f"{defaulted:,}", f"${f.loan_amnt.mean():,.0f}", f"{f.int_rate_pct.mean():.1f}%",
            fmt(donut), grade_line, fmt(term_bar), fmt(purpose_bar), fmt(heat), fmt(area),
            dti_line, emp_line, fmt(bubble), fmt(rate_bar), util_line, fmt(sc_fig), fmt(tree))


# ============================================================
# 8. CALLBACKS: PREDICT TABS (one function, used for both projects)
# ============================================================
def register_predict(p, ns, neg, pos, noun):
    @app.callback(Output(p + "acc-kpi", "children"), Output(p + "prec-kpi", "children"), Output(p + "rec-kpi", "children"),
                  Output(p + "f1-kpi", "children"), Output(p + "cm", "figure"), Output(p + "roc", "figure"),
                  Output(p + "imp", "figure"), Output(p + "prob", "figure"), Input(p + "thr", "value"))
    def predict_cb(t):
        pred = (ns.test_probability >= t).astype(int)
        cm = px.imshow(confusion_matrix(ns.y_test, pred, labels=[0, 1]), x=[neg, pos], y=[neg, pos], text_auto=True,
                       color_continuous_scale="Blues", labels={"x": "Predicted", "y": "Actual"})
        cm.update_layout(coloraxis_showscale=False)
        roc = px.line(x=ns.fpr, y=ns.tpr, labels={"x": "False positive rate", "y": "True positive rate"})
        roc.update_traces(line_color=BLUE, showlegend=False)
        roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "#b3c0d1"}, name="Random")
        imp = px.bar(x=ns.importance.values, y=ns.importance.index, orientation="h",
                     labels={"x": "Importance (drop in ROC-AUC)", "y": ""}, color_discrete_sequence=[BLUE])
        bins = np.linspace(0, 1, 26)
        centers = (bins[:-1] + bins[1:]) / 2
        pr = go.Figure()
        for name, val, color, fill in ((neg, 0, TEAL_RET, "rgba(47,111,176,.35)"), (pos, 1, RED, "rgba(239,112,121,.45)")):
            counts, _ = np.histogram(ns.test_probability[(ns.y_test == val).to_numpy()], bins=bins)
            pr.add_trace(go.Scatter(x=centers, y=counts, name=name, mode="lines", fill="tozeroy",
                                    line={"color": color, "width": 2, "shape": "spline"}, fillcolor=fill))
        pr.add_vline(x=t, line_dash="dash", line_color=DARK)
        pr.update_xaxes(title="Predicted probability", range=[0, 1]); pr.update_yaxes(title=noun)
        return (f"{accuracy_score(ns.y_test, pred):.1%}", f"{precision_score(ns.y_test, pred, zero_division=0):.1%}",
                f"{recall_score(ns.y_test, pred):.1%}", f"{f1_score(ns.y_test, pred):.1%}",
                fmt(cm), fmt(roc), fmt(imp), fmt(pr))
    return predict_cb


register_predict("l-", L, "No Default", "Default", "Loans")
register_predict("c-", C, "Retained", "Churned", "Customers")


# ============================================================
# 9. CALLBACKS: TRY A LOAN / TRY A CUSTOMER
# ============================================================
@app.callback(Output("lt-prob", "children"), Output("lt-verdict", "children"), Output("lt-verdict", "style"),
              Output("lt-gauge", "figure"), Output("lt-note", "children"),
              [Input("lt-" + c, "value") for c in LOAN_TRY_COLS] + [Input("l-thr", "value")])
def loan_try_cb(*vals):
    *vals, thr = vals
    thr = 0.25 if thr is None else thr
    row = {c: (L.defaults[c] if v is None else v) for c, v in zip(LOAN_TRY_COLS, vals)}
    row["sub_grade"] = L.SUBGRADE_NUM.get(row["sub_grade"], row["sub_grade"])  # letter code -> 1...35 (cleared field keeps the typical number)
    # in the data, "months since the last one" is empty when there is no such event (the model fills it with 120)
    if not row["has_delinq"]: row["mths_since_last_delinq"] = np.nan
    if not row["has_record"]: row["mths_since_last_record"] = np.nan
    frame = pd.DataFrame([row])[LOAN_TRY_COLS]
    num = [c for c in LOAN_TRY_COLS if c not in L.cat_cols]
    frame[num] = frame[num].astype(float)  # the imputers were fitted on float columns; whole numbers would be rejected
    prob = float(L.model.predict_proba(frame)[0, 1])
    return verdict_for(prob, thr, L.OVERALL_RATE, "default",
                       "High risk: flagged as likely to default", "Lower risk: not flagged")


@app.callback(Output("ct-prob", "children"), Output("ct-verdict", "children"), Output("ct-verdict", "style"),
              Output("ct-gauge", "figure"), Output("ct-note", "children"),
              [Input("ct-" + c, "value") for c in C.RAW] + [Input("c-thr", "value")])
def churn_try_cb(*vals):
    *vals, thr = vals
    thr = C.THR if thr is None else thr
    row = {c: (C.defaults[c] if v is None else v) for c, v in zip(C.RAW, vals)}
    frame = pd.DataFrame([row])[C.RAW]
    num = [c for c in C.RAW if c not in C.CAT]
    frame[num] = frame[num].astype(float)
    prob = float(C.model.predict_proba(frame)[0, 1])
    return verdict_for(prob, thr, C.df.Exited.mean(), "churn",
                       "High risk: flagged as likely to leave", "Lower risk: not flagged")


# ============================================================
# 10. CALLBACK: CHURN EXPLORE
# ============================================================
CHURN_EXPLORE_FIGS = ["donut", "age-line", "prod-bar", "geo-bar", "heat", "bal-area", "ten-line", "cred-bubble", "scatter", "treemap"]


@app.callback(
    [Output("c-" + k, "children") for k in ("n-kpi", "churn-kpi", "chn-kpi", "bal-kpi", "act-kpi")]
    + [Output("c-" + k, "figure") for k in CHURN_EXPLORE_FIGS],
    Input("c-geo", "value"), Input("c-sex", "value"), Input("c-mem", "value"), Input("c-age", "value"), Input("c-seg", "value"))
def churn_explore_cb(geo, sex, mem, min_age, seg):
    f = C.df[C.df.Age >= min_age]
    if geo != "All": f = f[f.Geography == geo]
    if sex != "All": f = f[f.Gender == sex]
    if mem != "All": f = f[f.IsActiveMember == mem]
    if seg != "All": f = f[f.ClusterName == seg]
    n = len(f)
    if n == 0:
        return ("0", "-", "0", "-", "-", *[fmt(go.Figure()) for _ in CHURN_EXPLORE_FIGS])
    churned = int(f.Exited.sum())
    overall = round(100 * f.Exited.mean(), 1)
    AGE = ["18-30", "31-40", "41-50", "51-60", "60+"]
    agrp = f.AgeGroup.astype(str)

    def rates(series, order):
        g = f.groupby(series, observed=False).Exited.agg(["mean", "size"]).reindex(order)
        return (g["mean"] * 100).round(1).fillna(0), g["size"].fillna(0).astype(int)

    donut = go.Figure(go.Pie(labels=["Retained", "Churned"], values=[n - churned, churned], hole=0.68, sort=False, direction="clockwise",
                             marker={"colors": [TEAL_RET, RED], "line": {"color": "#fff", "width": 3}}, textinfo="none",
                             hovertemplate="%{label}: %{value:,} customers<extra></extra>"))
    donut.add_annotation(text=f"<b>{overall}%</b><br>churned", showarrow=False, font={"size": 22})

    def line(series, order, xtitle):
        r, c = rates(series, order)
        fig = go.Figure(go.Scatter(x=[str(o) for o in order], y=r.values, mode="lines+markers", line={"color": RED, "width": 3},
                                   marker={"size": 10, "line": {"color": "#fff", "width": 2}}, customdata=c.values,
                                   hovertemplate="%{y}% churn (n=%{customdata:,})<extra></extra>"))
        fig.add_hline(y=overall, line_dash="dash", line_color=MUTED, line_width=1)
        fig.update_yaxes(title="Churn rate (%)", rangemode="tozero"); fig.update_xaxes(title=xtitle, type="category")
        return fmt(fig)

    age_line = line(agrp, AGE, "Age group")
    ten_line = line(f.Tenure, list(range(11)), "Tenure (years)")

    r, c = rates(f.NumOfProducts, [1, 2, 3, 4])
    prod = px.bar(x=["1", "2", "3", "4"], y=r.values, color_discrete_sequence=[RED], labels={"x": "", "y": "Churn rate (%)"}, custom_data=[c.values])
    prod.update_traces(hovertemplate="%{y}% churn (n=%{customdata[0]:,})<extra></extra>")
    r, c = rates(f.Geography, ["France", "Germany", "Spain"])
    geo_bar = px.bar(y=["France", "Germany", "Spain"], x=r.values, orientation="h", color_discrete_sequence=[RED],
                     labels={"x": "Churn rate (%)", "y": ""}, custom_data=[c.values])
    geo_bar.update_traces(hovertemplate="%{x}% churn (n=%{customdata[0]:,})<extra></extra>"); geo_bar.update_yaxes(autorange="reversed")

    z, txt = [], []
    for lab in AGE:
        zr, tr = [], []
        for act in (0, 1):
            m = f[(agrp == lab) & (f.IsActiveMember == act)]
            if len(m) < 30:
                zr.append(None); tr.append("n<30" if len(m) else "-")
            else:
                zr.append(round(m.Exited.mean() * 100, 1)); tr.append(f"{m.Exited.mean() * 100:.1f}%<br>n={len(m):,}")
        z.append(zr); txt.append(tr)
    heat = go.Figure(go.Heatmap(z=z, x=["Inactive", "Active"], y=AGE, text=txt, texttemplate="%{text}", zmin=0, zmax=100, showscale=False,
                                xgap=3, ygap=3, colorscale=[[0, "#fdf1ea"], [1, RED_DARK]],
                                hovertemplate="%{y}, %{x}: %{z}% churn<extra></extra>"))
    heat.update_yaxes(autorange="reversed")

    bucket = (np.minimum(f.Balance // 25000, 9) * 25).astype(int).astype(str) + "k"
    blabels = [f"{i * 25}k" for i in range(10)]
    ct = pd.crosstab(bucket, f.ChurnLabel).reindex(index=blabels, columns=["Retained", "Churned"]).fillna(0)
    area = go.Figure()
    for name, color, fillc in (("Retained", TEAL_RET, "rgba(47,111,176,.55)"), ("Churned", RED, "rgba(239,112,121,.65)")):
        area.add_trace(go.Scatter(x=blabels, y=ct[name].values, name=name, mode="lines+markers", stackgroup="one",
                                  line={"color": color, "width": 2, "shape": "spline"}, fillcolor=fillc))
    area.update_xaxes(title="Balance (EUR, bucket start)"); area.update_yaxes(title="Customers")

    cbands = {"Poor": f.CreditScore < 580, "Fair": f.CreditScore.between(580, 669), "Good": f.CreditScore.between(670, 739),
              "V.good": f.CreditScore.between(740, 799), "Excel.": f.CreditScore >= 800}
    cn = np.array([int(m.sum()) for m in cbands.values()])
    cr = np.array([round(100 * f.Exited[m].mean(), 1) if m.any() else 0 for m in cbands.values()])
    bubble = go.Figure(go.Scatter(x=list(cbands), y=cr, mode="markers",
                                  marker={"size": cn, "sizemode": "area", "sizeref": 2 * max(cn.max(), 1) / (55 ** 2),
                                          "color": "rgba(239,112,121,.55)", "line": {"color": RED, "width": 1.5}},
                                  customdata=cn, hovertemplate="%{x}: %{y}% churn (n=%{customdata:,})<extra></extra>"))
    bubble.update_yaxes(title="Churn rate (%)", range=[0, 40]); bubble.update_xaxes(type="category")

    step = max(1, n // 1500)
    sc = f.iloc[::step].sort_values("Exited")
    sc_fig = px.scatter(sc, x="Age", y="Balance", color="ChurnLabel", color_discrete_map={"Retained": TEAL_RET, "Churned": RED},
                        category_orders={"ChurnLabel": ["Retained", "Churned"]}, labels={"Balance": "Balance (EUR)", "ChurnLabel": ""})
    sc_fig.update_xaxes(range=[15, 95])

    tg = f.groupby(["Geography", "Gender"], observed=True).Exited.agg(["sum", "size"]).reset_index()
    ids, labels, parents, values, rate_, text = ["all"], ["All customers"], [""], [0], [overall], [""]
    for geo_name, gdf in tg.groupby("Geography", observed=True):
        gid = f"g-{geo_name}"
        ids.append(gid); labels.append(geo_name); parents.append("all"); values.append(0)
        rate_.append(round(100 * gdf["sum"].sum() / gdf["size"].sum(), 1)); text.append("")
        for _, row in gdf.iterrows():
            ids.append(f"{gid}-{row.Gender}"); labels.append(str(row.Gender)); parents.append(gid); values.append(int(row["size"]))
            rate_.append(round(100 * row["sum"] / row["size"], 1))
            text.append(f"<b>{100 * row['sum'] / row['size']:.1f}% churn</b><br>{row.Gender}<br>{int(row['size']):,} customers")
    tree = go.Figure(go.Treemap(ids=ids, labels=labels, parents=parents, values=values, branchvalues="remainder", customdata=rate_,
                                text=text, textinfo="text",
                                marker={"colors": rate_, "colorscale": [[0, "#fbe9df"], [1, RED_DARK]], "cmin": 0, "cmax": 40,
                                        "line": {"width": 2, "color": "#ffffff"}, "showscale": False},
                                root_color="#ffffff", pathbar={"visible": False}, textfont={"size": 14},
                                hovertemplate="%{label}: %{customdata:.1f}% churn, %{value:,} customers<extra></extra>"))

    return (f"{n:,}", f"{overall}%", f"{churned:,}", f"{f.Balance.mean():,.0f} EUR", f"{f.IsActiveMember.mean():.0%}",
            fmt(donut), age_line, fmt(prod), fmt(geo_bar), fmt(heat), fmt(area), ten_line, fmt(bubble), fmt(sc_fig), fmt(tree))


# ============================================================
# RUN: starts the dashboard and opens it in Chrome by itself
# ============================================================
if __name__ == "__main__":
    import os
    import subprocess
    import threading
    import webbrowser

    URL = "http://127.0.0.1:8050"

    def open_in_chrome():
        paths = [
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
        ]
        chrome = next((c for c in paths if os.path.exists(c)), None)
        if chrome:
            subprocess.Popen([chrome, URL])
        else:
            webbrowser.open(URL)  # Chrome not found: use the default browser

    threading.Timer(1.5, open_in_chrome).start()
    app.run(debug=False, port=8050)
