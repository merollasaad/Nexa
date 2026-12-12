
from pathlib import Path

import dash_bootstrap_components as dbc
from dash import Dash, Input, Output, dcc, html
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ============================================================
# 1. LOAD DATA
# ============================================================
HERE = Path(__file__).parent
raw = pd.read_csv(HERE / "loan_clean.csv")
df = raw.copy()
df["result"] = df["loan_status"].map({0: "No Default", 1: "Default"})
df["Grade"] = df["sub_grade"].str[0]
df["TermLabel"] = df["term_months"].astype(str) + " months"


def band(s, bins, labels):
    """Cut a numeric column into labelled bands (stored as text)."""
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

# ============================================================
# 3. MODEL (same steps as the Loan_Modling notebook)
# ============================================================
# Best model in the notebook: HistGradientBoosting (Test AUC 0.961)
X = raw.drop(columns=["loan_status", "installment", "pub_rec", "addr_state"])
y = raw["loan_status"]
_order = [g + str(i) for g in "ABCDEFG" for i in range(1, 6)]
X["sub_grade"] = X["sub_grade"].map({g: i + 1 for i, g in enumerate(_order)})

cat_cols = ["purpose", "home_ownership", "verification_status"]
log_cols = ["annual_inc", "revol_bal"]
since_cols = ["mths_since_last_delinq", "mths_since_last_record"]
num_cols = [c for c in X.columns if c not in cat_cols + log_cols + since_cols]

preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("log", Pipeline([("log", FunctionTransformer(np.log1p)), ("sc", StandardScaler())]), log_cols),
    ("since", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=120)),
                        ("sc", StandardScaler())]), since_cols),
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

# Results copied from the modelling notebook (results_df)
CMP = pd.DataFrame([
    ("HistGradientBoosting", 0.961, 0.838, 0.764), ("Gradient Boosting", 0.937, 0.755, 0.691),
    ("Stacking", 0.932, 0.756, 0.687), ("Random Forest", 0.927, 0.743, 0.675),
    ("SVM RBF", 0.915, 0.634, 0.638), ("KNN", 0.913, 0.722, 0.674),
    ("Logistic Regression", 0.857, 0.549, 0.549), ("SVM Linear", 0.857, 0.550, 0.551),
    ("Decision Tree", 0.854, 0.526, 0.556),
], columns=["Model", "Test AUC", "PR-AUC", "F1 at best threshold"])

# ============================================================
# 4. FINDINGS + DATA PREPARATION TABLES (computed from the data)
# ============================================================
def pct(mask):
    s = df[mask]
    return f"{s['loan_status'].mean():.0%}" if len(s) else "-"


FINDINGS = [
    (pct(df.Grade.isin(["E", "F", "G"])), f"default for grades E-G, against {pct(df.Grade.isin(['A', 'B']))} for grades A-B"),
    (pct(df.term_months == max(TERMS)), f"default on {max(TERMS)}-month loans, against {pct(df.term_months == min(TERMS))} on {min(TERMS)}-month loans"),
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
     ", ".join(f"{c}: {_n(v)}" for c, v in _missing.head(4).items()) + (" ..." if len(_missing) > 4 else "") if len(_missing) else "0 NaNs in every column",
     _n(raw.isna().any(axis=1).sum())),
    ("Imputation rule", "emp_length and other numbers", "Median fill, then standardised",
     "mths_since_last_delinq and mths_since_last_record: constant 120 (no event on file)", "-"),
    ("Full-row duplicates", "all",
     "None found" if raw.duplicated().sum() == 0 else "Found - see rows",
     "duplicated() == 0" if raw.duplicated().sum() == 0 else "duplicated().sum()", _n(raw.duplicated().sum())),
    ("Category text consistency", ", ".join(cat_cols + ["sub_grade"]),
     "No variants found" if sum(_variants.values()) + sum(_stray.values()) == 0 else "Variants found - merge them",
     f"{_clean_labels} clean labels", _n(sum(_stray.values()) + sum(_variants.values()))),
]
_RULES = [
    ("Loan amount <= 0", raw.loan_amnt <= 0),
    ("Annual income <= 0", raw.annual_inc <= 0),
    ("Interest rate out of 0-40%", ~raw.int_rate_pct.between(0, 40)),
    ("Negative DTI", raw.dti < 0),
    ("Negative revolving utilisation", raw.revol_util_pct < 0),
    ("Term not in {36, 60}", ~raw.term_months.isin([36, 60])),
    ("Target not in {0, 1}", ~raw.loan_status.isin([0, 1])),
    ("Employment length out of 0-10", raw.emp_length.notna() & ~raw.emp_length.between(0, 10)),
]
for _label, _mask in _RULES:
    DECISIONS.append((f"Validation: {_label}", "-",
                      "No invalid values" if _mask.sum() == 0 else "Rows flagged - review them",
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


def decisions_table(rows):
    head = html.Thead(html.Tr([html.Th(h, style={"color": MUTED, "fontSize": "12px", "fontWeight": "600",
                                                  "textAlign": "right" if h == "Rows" else "left"})
                               for h in ("Check", "Columns", "Finding / action", "Rows")]))
    body = html.Tbody([html.Tr([
        html.Td(chk, style={"fontWeight": "500"}),
        html.Td(cols),
        html.Td([html.Div(act, style={"fontWeight": "500"}), html.Div(det, style={"fontSize": "12px", "color": MUTED})]),
        html.Td(n, style={"textAlign": "right"}),
    ]) for chk, cols, act, det, n in rows])
    return dbc.Table([head, body], hover=True, size="sm", responsive=True)


FEATURES = pd.DataFrame([
    ("sub_grade", "A1...G5 as 1...35", "Keeps the order from safest to riskiest"),
    ("annual_inc, revol_bal", "log1p then standardised", "Reduce skew"),
    ("mths_since_last_delinq, mths_since_last_record", "Missing filled with 120", "Missing usually means no such event on file"),
    ("purpose, home_ownership, verification_status", "One-hot encoding", "Model-ready matrix"),
    ("Grade, DTIBand, IncBand, RateBand, UtilBand, AmtBand", "Letter grade and value bands", "Used only for the Explore charts, never by the model"),
], columns=["Feature", "Definition", "Why"])

# ============================================================
# 5. APP + STYLE
# ============================================================
app = Dash(__name__, external_stylesheets=[dbc.themes.FLATLY])
app.title = "Loan Default | Dashboard"
BLUE, DARK, TEAL, RED, MUTED = "#2563eb", "#17243a", "#16a6a0", "#ef7079", "#758399"
TEAL_RET, RED_DARK = "#2f6fb0", "#c2410c"
COLORS = {"No Default": TEAL_RET, "Default": RED}
PANEL = {"background": "#fff", "border": "1px solid #e7edf5", "borderRadius": "18px", "padding": "20px", "height": "100%"}
HERO = {"background": "linear-gradient(115deg,#101f3a,#1d3976 70%,#2755a1)", "borderRadius": "22px",
        "padding": "35px", "color": "white", "marginBottom": "22px"}

def metric_card(title, vid, accent=BLUE):
    return html.Div([
        html.Div(style={"width": "31px", "height": "4px", "background": accent, "borderRadius": "8px", "marginBottom": "15px"}),
        html.Div(title, style={"fontSize": "12px", "fontWeight": "700", "textTransform": "uppercase", "color": MUTED}),
        html.H3(id=vid, children="—", style={"fontWeight": "800", "marginTop": "8px", "fontSize": "29px"}),
    ], style=PANEL)


def chart_panel(title, sub, gid, h=315):
    return html.Div([
        html.H5(title, style={"fontWeight": "750", "fontSize": "17px"}),
        html.P(sub, style={"color": MUTED, "fontSize": "12px"}),
        dcc.Graph(id=gid, style={"height": f"{h}px"}, config={"displayModeBar": False}),
    ], style=PANEL)


def static_panel(title, sub, fig, h=315, style=PANEL):
    return html.Div([
        html.H5(title, style={"fontWeight": "750", "fontSize": "17px"}),
        html.P(sub, style={"color": MUTED, "fontSize": "12px"}),
        dcc.Graph(figure=fmt(fig), style={"height": f"{h}px"}, config={"displayModeBar": False}),
    ], style=style)


def finding_card(big, text):
    return html.Div([html.Div(big, style={"fontSize": "26px", "fontWeight": "800", "color": RED}),
                     html.Div(text, style={"fontSize": "13px", "color": MUTED})], style=PANEL)


def table_panel(title, sub, frame):
    return html.Div([
        html.H5(title, style={"fontWeight": "750", "fontSize": "17px"}),
        html.P(sub, style={"color": MUTED, "fontSize": "12px"}),
        dbc.Table.from_dataframe(frame, striped=False, bordered=False, hover=True, size="sm", responsive=True),
    ], style=PANEL)


def fmt(fig):
    fig.update_layout(template="plotly_white", margin={"l": 25, "r": 20, "t": 18, "b": 25},
                      legend={"orientation": "h", "y": -0.22}, colorway=[BLUE, TEAL, RED])
    return fig


def dd(label, vid, options, md):
    return dbc.Col([html.Label(label, className="fw-bold mb-2"),
                    dcc.Dropdown(id=vid, options=options, value="All", clearable=False)], md=md)


# ============================================================
# 6. LAYOUT
# ============================================================
RATE_MIN, RATE_MAX = int(np.floor(df.int_rate_pct.min())), int(np.ceil(df.int_rate_pct.max()))
ALL = [{"label": "All", "value": "All"}]

explore = html.Div([
    dbc.Row([dbc.Col(finding_card(b, t), lg=3, sm=6, className="mb-3") for b, t in FINDINGS]),
    html.Div(dbc.Row([
        dd("Loan purpose", "purpose", [{"label": "All purposes", "value": "All"}] + [{"label": p.replace("_", " ").title(), "value": p} for p in sorted(df.purpose.unique())], 3),
        dd("Term", "term", [{"label": "All terms", "value": "All"}] + [{"label": f"{t} months", "value": int(t)} for t in TERMS], 3),
        dd("Home ownership", "home", [{"label": "All", "value": "All"}] + [{"label": h.title(), "value": h} for h in sorted(df.home_ownership.unique())], 3),
        dbc.Col([html.Label("Minimum interest rate (%)", className="fw-bold mb-2"),
                 dcc.Slider(id="minrate", min=RATE_MIN, max=RATE_MAX, step=1, value=RATE_MIN,
                            marks={i: str(i) for i in range(RATE_MIN, RATE_MAX + 1, 5)},
                            tooltip={"placement": "bottom"})], md=3),
    ], align="center"), style={**PANEL, "marginBottom": "18px"}),
    dbc.Row([dbc.Col(metric_card("Loans", "n-kpi"), lg=True, sm=6, className="mb-3"),
             dbc.Col(metric_card("Default rate", "def-kpi", RED), lg=True, sm=6, className="mb-3"),
             dbc.Col(metric_card("Defaulted", "dn-kpi", "#a855f7"), lg=True, sm=6, className="mb-3"),
             dbc.Col(metric_card("Average loan", "amt-kpi", TEAL), lg=True, sm=6, className="mb-3"),
             dbc.Col(metric_card("Average interest rate", "rate-kpi", "#f6a34d"), lg=True, sm=6, className="mb-3")]),
    dbc.Row([dbc.Col(chart_panel("Outcome split", "Share of the loans in view that defaulted", "donut"), lg=4, className="mb-3"),
             dbc.Col(chart_panel("Default rate by grade", "A = safest, G = riskiest. Dashed line is the overall rate", "grade-line"), lg=4, className="mb-3"),
             dbc.Col(chart_panel("Default rate by term", "Short against long loans", "term-bar"), lg=4, className="mb-3")]),
    dbc.Row([dbc.Col(chart_panel("Default rate by purpose", "Share of loans that defaulted in each purpose", "purpose-bar"), lg=4, className="mb-3"),
             dbc.Col(chart_panel("Default rate by grade and term", "Darker means higher. Cells under 30 loans are hidden", "heat"), lg=4, className="mb-3"),
             dbc.Col(chart_panel("Loans by amount", "Stacked area of loans per amount band, by outcome", "amt-area"), lg=4, className="mb-3")]),
    dbc.Row([dbc.Col(chart_panel("Default rate by DTI", "Debt-to-income band. Dashed line is the overall rate", "dti-line"), lg=4, className="mb-3"),
             dbc.Col(chart_panel("Default rate by employment length", "Years in the current job. Dashed line is the overall rate", "emp-line"), lg=4, className="mb-3"),
             dbc.Col(chart_panel("Default rate by income band", "Bubble size is the number of loans", "inc-bubble"), lg=4, className="mb-3")]),
    dbc.Row([dbc.Col(chart_panel("Default rate by interest rate", "Each bar is an interest-rate band", "rate-bar"), lg=4, className="mb-3"),
             dbc.Col(chart_panel("Default rate by revolving utilisation", "Share of the revolving credit line in use", "util-line"), lg=4, className="mb-3"),
             dbc.Col(chart_panel("Interest rate vs. DTI", "Each dot is a loan (up to 1,500 shown)", "scatter"), lg=4, className="mb-3")]),
    dbc.Row([dbc.Col(chart_panel("Loans by home ownership and verification", "Tile size is loans, colour is default rate", "treemap", h=300), className="mb-3")]),
    html.P("Rates for groups under 30 loans are noisy. Filters apply to every chart and number above.", style={"color": MUTED, "fontSize": "12px"}),
])

model_tab = html.Div([
    html.Div(dbc.Row([
        dbc.Col([html.H5("Decision threshold", className="fw-bold mb-1"),
                 html.P(f"HistGradientBoosting on the cleaned loan data, scored on {len(X_test):,} held-out loans. Lower the threshold to catch more defaults and accept more false alarms.",
                        style={"fontSize": "13px", "color": MUTED})], lg=5),
        dbc.Col(dcc.Slider(id="thr", min=0.1, max=0.9, step=0.05, value=0.25,
                           marks={0.1: "0.1", 0.3: "0.3", 0.5: "0.5", 0.7: "0.7", 0.9: "0.9"},
                           tooltip={"placement": "bottom", "always_visible": True}), lg=7, className="pt-3"),
    ], align="center"), style={**PANEL, "marginBottom": "18px"}),
    dbc.Row([dbc.Col(metric_card("Accuracy", "acc-kpi"), lg=3, sm=6, className="mb-3"),
             dbc.Col(metric_card("Precision", "prec-kpi", TEAL), lg=3, sm=6, className="mb-3"),
             dbc.Col(metric_card("Recall", "rec-kpi", "#f6a34d"), lg=3, sm=6, className="mb-3"),
             dbc.Col(metric_card("F1", "f1-kpi", RED), lg=3, sm=6, className="mb-3")]),
    dbc.Row([dbc.Col(chart_panel("Confusion matrix", "Actual (rows) against predicted (columns)", "cm"), lg=4, className="mb-3"),
             dbc.Col(chart_panel("ROC curve", f"ROC-AUC {auc:.3f} (0.5 = random)", "roc"), lg=4, className="mb-3"),
             dbc.Col(chart_panel("What the model relies on", "Top 10 features by permutation importance (AUC drop)", "imp"), lg=4, className="mb-3")]),
    dbc.Row([dbc.Col(chart_panel("Predicted probabilities", "Test loans per probability bin, by actual outcome. The dashed line is the threshold", "prob"), lg=6, className="mb-3"),
             dbc.Col(table_panel("Model comparison", "Results from the modelling notebook on the same test split", CMP), lg=6, className="mb-3")]),
])

prep_tab = html.Div([
    html.Div(html.Div([html.H5("Cleaning decisions", style={"fontWeight": "750", "fontSize": "17px"}),
                       html.P("Every check, what it found and what was done", style={"color": MUTED, "fontSize": "12px"}),
                       decisions_table(DECISIONS)], style=PANEL), style={"marginBottom": "18px"}),
    table_panel("Features and encodings", "No feature uses loan_status. Dropped installment, pub_rec and addr_state.", FEATURES),
])

app.layout = html.Div(dbc.Container([
    html.Div([html.Div("ANALYTICS LAB  /  CLASSIFICATION", style={"fontSize": "12px", "letterSpacing": "2px", "color": "#bcd0ff"}),
              html.H1("Loan default", style={"fontWeight": "800", "fontSize": "36px"}),
              html.P(f"{len(df):,} loans. {OVERALL_RATE:.1%} defaulted.", style={"color": "#d6e1f5"})], style=HERO),
    dcc.Tabs(id="tabs", value="e", children=[
        dcc.Tab(label="Explore", value="e", children=explore),
        dcc.Tab(label="Predict default", value="m", children=model_tab),
        dcc.Tab(label="Data preparation", value="p", children=prep_tab),
    ]),
    html.P("Lending Club loan data · Cleaned in loan_EDA_final.ipynb", style={"color": "#94a3b8", "textAlign": "center", "fontSize": "12px", "marginTop": "22px"}),
], fluid=True, style={"maxWidth": "1260px"}), style={"background": "#f4f7fc", "minHeight": "100vh", "padding": "26px 12px"})

# static colour limits so colours do not jump when a filter changes
_heat_max = 100 * df.groupby(["Grade", "term_months"]).loan_status.mean().max()
_tree = df.groupby(["home_ownership", "verification_status"]).loan_status.mean() * 100
_tree_max = float(_tree.max())

# ============================================================
# 7. CALLBACK 1: EXPLORE TAB
# ============================================================
EXPLORE_OUTPUTS = ["donut", "grade-line", "term-bar", "purpose-bar", "heat", "amt-area",
                   "dti-line", "emp-line", "inc-bubble", "rate-bar", "util-line", "scatter", "treemap"]


@app.callback(
    [Output(k, "children") for k in ("n-kpi", "def-kpi", "dn-kpi", "amt-kpi", "rate-kpi")]
    + [Output(k, "figure") for k in EXPLORE_OUTPUTS],
    Input("purpose", "value"), Input("term", "value"), Input("home", "value"),
    Input("minrate", "value"))
def explore_cb(purpose, term, home, min_rate):
    f = df[df.int_rate_pct >= min_rate]
    if purpose != "All": f = f[f.purpose == purpose]
    if term != "All": f = f[f.term_months == term]
    if home != "All": f = f[f.home_ownership == home]
    n = len(f)
    if n == 0:
        return ("0", "-", "0", "-", "-", *[fmt(go.Figure()) for _ in EXPLORE_OUTPUTS])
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

    # 1 donut
    donut = go.Figure(go.Pie(labels=["No Default", "Default"], values=[n - defaulted, defaulted], hole=0.68, sort=False,
                             direction="clockwise", marker={"colors": [TEAL_RET, RED], "line": {"color": "#fff", "width": 3}},
                             textinfo="none", hovertemplate="%{label}: %{value:,} loans<extra></extra>"))
    donut.add_annotation(text=f"<b>{overall}%</b><br>defaulted", showarrow=False, font={"size": 22})

    # 2, 7, 8, 11 line charts with the overall reference line
    grade_line = line("Grade", GRADES, "Grade")
    dti_line = line("DTIBand", DTI_ORDER, "Debt-to-income (DTI)")
    emp_line = line("emp_length", list(range(11)), "Employment length (years)")
    util_line = line("UtilBand", UTIL_ORDER, "Revolving utilisation")

    # 3 term bar
    r, c = rates("TermLabel", TERM_LABELS)
    term_bar = px.bar(x=TERM_LABELS, y=r.values, color_discrete_sequence=[RED], labels={"x": "", "y": "Default rate (%)"}, custom_data=[c.values])
    term_bar.update_traces(hovertemplate="%{y}% default (n=%{customdata[0]:,})<extra></extra>")

    # 4 purpose bar (lowest at the bottom, highest at the top)
    r, c = rates("purpose", PURPOSES)
    purpose_bar = px.bar(y=[p.replace("_", " ").title() for p in PURPOSES], x=r.values, orientation="h",
                         color_discrete_sequence=[RED], labels={"x": "Default rate (%)", "y": ""}, custom_data=[c.values])
    purpose_bar.update_traces(hovertemplate="%{x}% default (n=%{customdata[0]:,})<extra></extra>")

    # 5 heatmap grade x term
    z, txt = [], []
    for g in GRADES:
        zr, tr = [], []
        for t in TERMS:
            m = f[(f.Grade == g) & (f.term_months == t)]
            if len(m) < 30:
                zr.append(None); tr.append("n<30" if len(m) else "-")
            else:
                zr.append(round(m.loan_status.mean() * 100, 1)); tr.append(f"{m.loan_status.mean() * 100:.1f}%<br>n={len(m):,}")
        z.append(zr); txt.append(tr)
    heat = go.Figure(go.Heatmap(z=z, x=TERM_LABELS, y=GRADES, text=txt, texttemplate="%{text}", zmin=0, zmax=_heat_max,
                                showscale=False, xgap=3, ygap=3, colorscale=[[0, "#fdf1ea"], [1, RED_DARK]],
                                hovertemplate="Grade %{y}, %{x}: %{z}% default<extra></extra>"))
    heat.update_yaxes(autorange="reversed")

    # 6 loan amount stacked area
    ct = pd.crosstab(f.AmtBand, f.result).reindex(index=AMT_ORDER, columns=["No Default", "Default"]).fillna(0)
    area = go.Figure()
    for name, color, fill in (("No Default", TEAL_RET, "rgba(47,111,176,.55)"), ("Default", RED, "rgba(239,112,121,.65)")):
        area.add_trace(go.Scatter(x=AMT_ORDER, y=ct[name].values, name=name, mode="lines+markers", stackgroup="one",
                                  line={"color": color, "width": 2, "shape": "spline"}, fillcolor=fill))
    area.update_xaxes(title="Loan amount ($)"); area.update_yaxes(title="Loans")

    # 9 income bubble
    r, c = rates("IncBand", INC_ORDER)
    cn = c.values
    bubble = go.Figure(go.Scatter(x=INC_ORDER, y=r.values, mode="markers",
                                  marker={"size": cn, "sizemode": "area", "sizeref": 2 * max(cn.max(), 1) / (55 ** 2),
                                          "color": "rgba(239,112,121,.55)", "line": {"color": RED, "width": 1.5}},
                                  customdata=cn, hovertemplate="%{x}: %{y}% default (n=%{customdata:,})<extra></extra>"))
    bubble.update_yaxes(title="Default rate (%)", rangemode="tozero"); bubble.update_xaxes(type="category", title="Annual income")

    # 10 interest rate band bar
    r, c = rates("RateBand", RATE_ORDER)
    rate_bar = px.bar(x=RATE_ORDER, y=r.values, color_discrete_sequence=[RED], labels={"x": "Interest rate", "y": "Default rate (%)"}, custom_data=[c.values])
    rate_bar.update_traces(hovertemplate="%{y}% default (n=%{customdata[0]:,})<extra></extra>")

    # 12 scatter
    step = max(1, n // 1500)
    sc = f.iloc[::step].sort_values("loan_status")
    sc_fig = px.scatter(sc, x="int_rate_pct", y="dti", color="result", color_discrete_map=COLORS,
                        category_orders={"result": ["No Default", "Default"]}, hover_data=["purpose", "sub_grade"],
                        labels={"int_rate_pct": "Interest rate (%)", "dti": "Debt-to-income (DTI)", "result": ""})

    # 13 treemap home ownership > verification status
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
                                marker={"colors": rate_, "colorscale": [[0, "#fbe9df"], [1, RED_DARK]], "cmin": 0, "cmax": _tree_max,
                                        "line": {"width": 2, "color": "#ffffff"}, "showscale": False},
                                root_color="#ffffff", pathbar={"visible": False}, textfont={"size": 14},
                                hovertemplate="%{label}: %{customdata:.1f}% default, %{value:,} loans<extra></extra>"))

    return (f"{n:,}", f"{overall}%", f"{defaulted:,}", f"${f.loan_amnt.mean():,.0f}", f"{f.int_rate_pct.mean():.1f}%",
            fmt(donut), grade_line, fmt(term_bar), fmt(purpose_bar), fmt(heat), fmt(area),
            dti_line, emp_line, fmt(bubble), fmt(rate_bar), util_line, fmt(sc_fig), fmt(tree))


# ============================================================
# 8. CALLBACK 2: PREDICT DEFAULT TAB
# ============================================================
@app.callback(Output("acc-kpi", "children"), Output("prec-kpi", "children"), Output("rec-kpi", "children"), Output("f1-kpi", "children"),
              Output("cm", "figure"), Output("roc", "figure"), Output("imp", "figure"), Output("prob", "figure"),
              Input("thr", "value"))
def model_cb(t):
    p = (test_probability >= t).astype(int)
    cm = px.imshow(confusion_matrix(y_test, p, labels=[0, 1]), x=["No Default", "Default"], y=["No Default", "Default"],
                   text_auto=True, color_continuous_scale="Blues", labels={"x": "Predicted", "y": "Actual"})
    cm.update_layout(coloraxis_showscale=False)
    roc = px.line(x=fpr, y=tpr, labels={"x": "False positive rate", "y": "True positive rate"})
    roc.update_traces(line_color=BLUE, showlegend=False)
    roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "#b3c0d1"}, name="Random")
    imp = px.bar(x=importance.values, y=importance.index, orientation="h", labels={"x": "Importance (AUC drop)", "y": ""}, color_discrete_sequence=[BLUE])
    bins = np.linspace(0, 1, 26)
    centers = (bins[:-1] + bins[1:]) / 2
    pr = go.Figure()
    for name, val, color, fill in (("No Default", 0, TEAL_RET, "rgba(47,111,176,.35)"), ("Default", 1, RED, "rgba(239,112,121,.45)")):
        counts, _ = np.histogram(test_probability[(y_test == val).to_numpy()], bins=bins)
        pr.add_trace(go.Scatter(x=centers, y=counts, name=name, mode="lines", fill="tozeroy",
                                line={"color": color, "width": 2, "shape": "spline"}, fillcolor=fill))
    pr.add_vline(x=t, line_dash="dash", line_color=DARK)
    pr.update_xaxes(title="Predicted default probability", range=[0, 1]); pr.update_yaxes(title="Loans")
    return (f"{accuracy_score(y_test, p):.1%}", f"{precision_score(y_test, p, zero_division=0):.1%}",
            f"{recall_score(y_test, p):.1%}", f"{f1_score(y_test, p):.1%}", fmt(cm), fmt(roc), fmt(imp), fmt(pr))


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
