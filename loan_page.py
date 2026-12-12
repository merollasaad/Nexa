from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from ui_common import BLUE, MUTED, RED, RED_DARK, TEAL_RET, chart, finding, gauge, hero, kpi, show_fig, table

HERE = Path(__file__).parent
INF = np.inf
DTI_ORDER = ["<10", "10-15", "15-20", "20-25", "25-30", "30+"]
INC_ORDER = ["<30k", "30-50k", "50-75k", "75-100k", "100-150k", "150k+"]
RATE_ORDER = ["<8%", "8-11%", "11-14%", "14-17%", "17-20%", "20%+"]
UTIL_ORDER = ["<20%", "20-40%", "40-60%", "60-80%", "80%+"]
AMT_ORDER = ["<5k", "5-10k", "10-15k", "15-20k", "20-25k", "25-30k", "30k+"]
CAT_COLS = ["purpose", "home_ownership", "verification_status"]
LOG_COLS = ["annual_inc", "revol_bal"]
SINCE_COLS = ["mths_since_last_delinq", "mths_since_last_record"]
COLORS = {"No Default": TEAL_RET, "Default": RED}
CMP = pd.DataFrame([
    ("HistGradientBoosting", 0.961, 0.838, 0.764), ("Gradient Boosting", 0.937, 0.755, 0.691),
    ("Stacking", 0.932, 0.756, 0.687), ("Random Forest", 0.927, 0.743, 0.675),
    ("SVM RBF", 0.915, 0.634, 0.638), ("KNN", 0.913, 0.722, 0.674),
    ("Logistic Regression", 0.857, 0.549, 0.549), ("SVM Linear", 0.857, 0.550, 0.551),
    ("Decision Tree", 0.854, 0.526, 0.556),
], columns=["Model", "Test AUC", "PR-AUC", "F1 at best threshold"])
FEATURES = pd.DataFrame([
    ("sub_grade", "A1...G5 as 1...35", "Keeps the order from safest to riskiest"),
    ("annual_inc, revol_bal", "log1p then standardised", "Reduce skew"),
    ("mths_since_last_delinq, mths_since_last_record", "Missing filled with 120", "Missing usually means no such event on file"),
    ("purpose, home_ownership, verification_status", "One-hot encoding", "Model-ready matrix"),
    ("Grade, DTIBand, IncBand, RateBand, UtilBand, AmtBand", "Letter grade and value bands", "Used only for the Explore charts, never by the model"),
], columns=["Feature", "Definition", "Why"])


def _band(s, bins, labels):
    return pd.cut(s, bins=bins, labels=labels, right=False).astype(str)


@st.cache_data(show_spinner=False)
def load_data():
    raw = pd.read_csv(HERE / "loan_clean.csv")
    df = raw.copy()
    df["result"] = df["loan_status"].map({0: "No Default", 1: "Default"})
    df["Grade"] = df["sub_grade"].str[0]
    df["TermLabel"] = df["term_months"].astype(str) + " months"
    df["DTIBand"] = _band(df["dti"], [-INF, 10, 15, 20, 25, 30, INF], DTI_ORDER)
    df["IncBand"] = _band(df["annual_inc"], [-INF, 30e3, 50e3, 75e3, 100e3, 150e3, INF], INC_ORDER)
    df["RateBand"] = _band(df["int_rate_pct"], [-INF, 8, 11, 14, 17, 20, INF], RATE_ORDER)
    df["UtilBand"] = _band(df["revol_util_pct"], [-INF, 20, 40, 60, 80, INF], UTIL_ORDER)
    df["AmtBand"] = _band(df["loan_amnt"], [-INF, 5e3, 10e3, 15e3, 20e3, 25e3, 30e3, INF], AMT_ORDER)
    return raw, df


@st.cache_resource(show_spinner="Training the loan model (first time only, about a minute)...")
def train_model():
    raw, df = load_data()
    X = raw.drop(columns=["loan_status", "installment", "pub_rec", "addr_state"])
    y = raw["loan_status"]
    order = [g + str(i) for g in "ABCDEFG" for i in range(1, 6)]
    X["sub_grade"] = X["sub_grade"].map({g: i + 1 for i, g in enumerate(order)})
    num_cols = [c for c in X.columns if c not in CAT_COLS + LOG_COLS + SINCE_COLS]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ("log", Pipeline([("log", FunctionTransformer(np.log1p)), ("sc", StandardScaler())]), LOG_COLS),
        ("since", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=120)), ("sc", StandardScaler())]), SINCE_COLS),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ], sparse_threshold=0)
    model = Pipeline([("prep", pre), ("clf", HistGradientBoostingClassifier(learning_rate=0.1, max_depth=5, max_iter=400,
                                                                            min_samples_leaf=50, random_state=42))])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model.fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc = roc_auc_score(y_test, prob)
    sample = X_test.sample(min(1500, len(X_test)), random_state=42)
    perm = permutation_importance(model, sample, y_test.loc[sample.index], scoring="roc_auc", n_repeats=3, random_state=42, n_jobs=1)
    importance = pd.Series(perm.importances_mean, index=X.columns).sort_values().tail(10)
    defaults = {}
    for col in X.columns:
        if col in CAT_COLS:
            defaults[col] = X[col].mode()[0]
        elif col in SINCE_COLS:
            defaults[col] = np.nan
        else:
            defaults[col] = X[col].median()
    return {"model": model, "defaults": defaults, "columns": list(X.columns), "y_test": y_test.to_numpy(), "prob": prob, "fpr": fpr, "tpr": tpr, "auc": auc, "importance": importance, "n_test": len(X_test)}


def _pct(df, mask):
    s = df[mask]
    return f"{s['loan_status'].mean():.0%}" if len(s) else "-"


def findings(df, terms):
    return [
        (_pct(df, df.Grade.isin(["E", "F", "G"])), f"default for grades E-G, against {_pct(df, df.Grade.isin(['A', 'B']))} for grades A-B"),
        (_pct(df, df.term_months == max(terms)), f"default on {max(terms)}-month loans, against {_pct(df, df.term_months == min(terms))} on {min(terms)}-month loans"),
        (_pct(df, df.int_rate_pct >= 15), f"default at 15% interest or more, against {_pct(df, df.int_rate_pct < 10)} under 10%"),
        (_pct(df, df.dti > 20), f"default when DTI is above 20, against {_pct(df, df.dti <= 10)} at 10 or below"),
    ]


@st.cache_data(show_spinner=False)
def decisions_table(n_test):
    raw, df = load_data()
    overall = df["loan_status"].mean()
    n = lambda x: f"{int(x):,}"
    miss = raw.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    cc = CAT_COLS + ["sub_grade"]
    stray = {c: int((raw[c].astype(str) != raw[c].astype(str).str.strip()).sum()) for c in cc}
    variants = {c: raw[c].nunique() - raw[c].astype(str).str.strip().str.lower().nunique() for c in cc}
    clean_labels = " / ".join(f"{raw[c].nunique()}" for c in cc)
    rows = [
        ("Missing values", ", ".join(miss.index) if len(miss) else "all",
         f"{len(miss)} columns have NaNs - filled inside the model" if len(miss) else "None found - no imputation",
         (", ".join(f"{c}: {n(v)}" for c, v in miss.head(4).items()) + (" ..." if len(miss) > 4 else "")) if len(miss) else "0 NaNs in every column",
         n(raw.isna().any(axis=1).sum())),
        ("Imputation rule", "emp_length and other numbers", "Median fill, then standardised",
         "mths_since_last_delinq and mths_since_last_record: constant 120 (no event on file)", "-"),
        ("Full-row duplicates", "all", "None found" if raw.duplicated().sum() == 0 else "Found - see rows",
         "duplicated() == 0" if raw.duplicated().sum() == 0 else "duplicated().sum()", n(raw.duplicated().sum())),
        ("Category text consistency", ", ".join(cc),
         "No variants found" if sum(variants.values()) + sum(stray.values()) == 0 else "Variants found - merge them",
         f"{clean_labels} clean labels", n(sum(stray.values()) + sum(variants.values()))),
    ]
    rules = [
        ("Loan amount <= 0", raw.loan_amnt <= 0), ("Annual income <= 0", raw.annual_inc <= 0),
        ("Interest rate out of 0-40%", ~raw.int_rate_pct.between(0, 40)), ("Negative DTI", raw.dti < 0),
        ("Negative revolving utilisation", raw.revol_util_pct < 0), ("Term not in {36, 60}", ~raw.term_months.isin([36, 60])),
        ("Target not in {0, 1}", ~raw.loan_status.isin([0, 1])),
        ("Employment length out of 0-10", raw.emp_length.notna() & ~raw.emp_length.between(0, 10)),
    ]
    for label, mask in rules:
        rows.append((f"Validation: {label}", "-", "No invalid values" if mask.sum() == 0 else "Rows flagged - review them", "Domain rule check", n(mask.sum())))

    def iqr(c):
        q1, q3 = raw[c].quantile([0.25, 0.75])
        k = 1.5 * (q3 - q1)
        return int(((raw[c] < q1 - k) | (raw[c] > q3 + k)).sum())

    for c, act in (("annual_inc", "Retained (log1p in the model)"), ("revol_bal", "Retained (log1p in the model)"),
                   ("dti", "Retained (real values)"), ("loan_amnt", "Retained (real values)")):
        rows.append(("IQR outliers", c, act, "1.5 x IQR rule; large loans and incomes are plausible", n(iqr(c))))
    rows += [
        ("Target balance", "loan_status", "Kept as the label, stratified split", f"0 = No Default, 1 = Default ({overall:.1%} default)", n(raw.loan_status.sum())),
        ("Dropped columns", "installment, pub_rec, addr_state", "Removed before modelling", "Not used by the final model", "-"),
        ("Sub-grade", "sub_grade", "A1...G5 mapped to 1...35", "Keeps the order from safest to riskiest", "-"),
        ("Categories", ", ".join(CAT_COLS), "One-hot encoded", "Models need numbers", "-"),
        ("Train / test split", "all rows", "80% train, 20% test", "Stratified, random_state=42", f"{n(n_test)} test"),
    ]
    return pd.DataFrame(rows, columns=["Check", "Columns", "Finding / action", "Detail", "Rows"])


def _rates(f, key, order):
    g = f.groupby(key, observed=False).loan_status.agg(["mean", "size"]).reindex(order)
    return (g["mean"] * 100).round(1).fillna(0), g["size"].fillna(0).astype(int)


def _line(f, key, order, xtitle, overall):
    r, c = _rates(f, key, order)
    fig = go.Figure(go.Scatter(x=[str(o) for o in order], y=r.values, mode="lines+markers", line={"color": RED, "width": 3},
                               marker={"size": 10, "line": {"color": "#fff", "width": 2}}, customdata=c.values,
                               hovertemplate="%{y}% default (n=%{customdata:,})<extra></extra>"))
    fig.add_hline(y=overall, line_dash="dash", line_color=MUTED, line_width=1)
    fig.update_yaxes(title="Default rate (%)", rangemode="tozero")
    fig.update_xaxes(title=xtitle, type="category")
    return fig


def explore_figs(f, meta, overall):
    GRADES, TERMS, PURPOSES = meta["grades"], meta["terms"], meta["purposes"]
    TERM_LABELS = [f"{t} months" for t in TERMS]
    n, defaulted = len(f), int(f.loan_status.sum())
    out = {}
    donut = go.Figure(go.Pie(labels=["No Default", "Default"], values=[n - defaulted, defaulted], hole=0.68, sort=False, direction="clockwise",
                             marker={"colors": [TEAL_RET, RED], "line": {"color": "#fff", "width": 3}}, textinfo="none",
                             hovertemplate="%{label}: %{value:,} loans<extra></extra>"))
    donut.add_annotation(text=f"<b>{overall}%</b><br>defaulted", showarrow=False, font={"size": 22})
    out["donut"] = donut
    out["grade"] = _line(f, "Grade", GRADES, "Grade", overall)
    out["dti"] = _line(f, "DTIBand", DTI_ORDER, "Debt-to-income (DTI)", overall)
    out["emp"] = _line(f, "emp_length", list(range(11)), "Employment length (years)", overall)
    out["util"] = _line(f, "UtilBand", UTIL_ORDER, "Revolving utilisation", overall)

    r, c = _rates(f, "TermLabel", TERM_LABELS)
    term = px.bar(x=TERM_LABELS, y=r.values, color_discrete_sequence=[RED], labels={"x": "", "y": "Default rate (%)"}, custom_data=[c.values])
    term.update_traces(hovertemplate="%{y}% default (n=%{customdata[0]:,})<extra></extra>")
    out["term"] = term

    r, c = _rates(f, "purpose", PURPOSES)
    pur = px.bar(y=[p.replace("_", " ").title() for p in PURPOSES], x=r.values, orientation="h", color_discrete_sequence=[RED],
                 labels={"x": "Default rate (%)", "y": ""}, custom_data=[c.values])
    pur.update_traces(hovertemplate="%{x}% default (n=%{customdata[0]:,})<extra></extra>")
    out["purpose"] = pur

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
    heat = go.Figure(go.Heatmap(z=z, x=TERM_LABELS, y=GRADES, text=txt, texttemplate="%{text}", zmin=0, zmax=meta["heat_max"], showscale=False,
                                xgap=3, ygap=3, colorscale=[[0, "#fdf1ea"], [1, RED_DARK]], hovertemplate="Grade %{y}, %{x}: %{z}% default<extra></extra>"))
    heat.update_yaxes(autorange="reversed")
    out["heat"] = heat

    ct = pd.crosstab(f.AmtBand, f.result).reindex(index=AMT_ORDER, columns=["No Default", "Default"]).fillna(0)
    area = go.Figure()
    for name, color, fill in (("No Default", TEAL_RET, "rgba(47,111,176,.55)"), ("Default", RED, "rgba(239,112,121,.65)")):
        area.add_trace(go.Scatter(x=AMT_ORDER, y=ct[name].values, name=name, mode="lines+markers", stackgroup="one",
                                  line={"color": color, "width": 2, "shape": "spline"}, fillcolor=fill))
    area.update_xaxes(title="Loan amount ($)")
    area.update_yaxes(title="Loans")
    out["area"] = area

    r, c = _rates(f, "IncBand", INC_ORDER)
    cn = c.values
    bub = go.Figure(go.Scatter(x=INC_ORDER, y=r.values, mode="markers",
                               marker={"size": cn, "sizemode": "area", "sizeref": 2 * max(cn.max(), 1) / (55 ** 2),
                                       "color": "rgba(239,112,121,.55)", "line": {"color": RED, "width": 1.5}},
                               customdata=cn, hovertemplate="%{x}: %{y}% default (n=%{customdata:,})<extra></extra>"))
    bub.update_yaxes(title="Default rate (%)", rangemode="tozero")
    bub.update_xaxes(type="category", title="Annual income")
    out["bubble"] = bub

    r, c = _rates(f, "RateBand", RATE_ORDER)
    rb = px.bar(x=RATE_ORDER, y=r.values, color_discrete_sequence=[RED], labels={"x": "Interest rate", "y": "Default rate (%)"}, custom_data=[c.values])
    rb.update_traces(hovertemplate="%{y}% default (n=%{customdata[0]:,})<extra></extra>")
    out["rate"] = rb

    step = max(1, n // 1500)
    sc = f.iloc[::step].sort_values("loan_status")
    out["scatter"] = px.scatter(sc, x="int_rate_pct", y="dti", color="result", color_discrete_map=COLORS,
                                category_orders={"result": ["No Default", "Default"]}, hover_data=["purpose", "sub_grade"],
                                labels={"int_rate_pct": "Interest rate (%)", "dti": "Debt-to-income (DTI)", "result": ""})

    tg = f.groupby(["home_ownership", "verification_status"]).loan_status.agg(["sum", "size"]).reset_index()
    ids, lbl, parents, values, rate_, text = ["all"], ["All loans"], [""], [0], [overall], [""]
    for h, hdf in tg.groupby("home_ownership"):
        hid = f"h-{h}"
        ids.append(hid); lbl.append(h.title()); parents.append("all"); values.append(0)
        rate_.append(round(100 * hdf["sum"].sum() / hdf["size"].sum(), 1)); text.append("")
        for _, row in hdf.iterrows():
            ids.append(f"{hid}-{row.verification_status}"); lbl.append(str(row.verification_status)); parents.append(hid)
            values.append(int(row["size"])); rate_.append(round(100 * row["sum"] / row["size"], 1))
            text.append(f"<b>{100 * row['sum'] / row['size']:.1f}% default</b><br>{row.verification_status}<br>{int(row['size']):,} loans")
    out["tree"] = go.Figure(go.Treemap(ids=ids, labels=lbl, parents=parents, values=values, branchvalues="remainder", customdata=rate_,
                                       text=text, textinfo="text",
                                       marker={"colors": rate_, "colorscale": [[0, "#fbe9df"], [1, RED_DARK]], "cmin": 0, "cmax": meta["tree_max"],
                                               "line": {"width": 2, "color": "#ffffff"}, "showscale": False},
                                       root_color="#ffffff", pathbar={"visible": False}, textfont={"size": 14},
                                       hovertemplate="%{label}: %{customdata:.1f}% default, %{value:,} loans<extra></extra>"))
    return out


def explore_tab(df, meta):
    for c, (b, t) in zip(st.columns(4), findings(df, meta["terms"])):
        with c:
            finding(b, t)
    rmin, rmax = int(np.floor(df.int_rate_pct.min())), int(np.ceil(df.int_rate_pct.max()))
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        purpose = c1.selectbox("Loan purpose", ["All"] + sorted(df.purpose.unique()), key="ln_purpose",
                               format_func=lambda p: "All purposes" if p == "All" else p.replace("_", " ").title())
        term = c2.selectbox("Term", ["All"] + [int(t) for t in meta["terms"]], key="ln_term",
                            format_func=lambda t: "All terms" if t == "All" else f"{t} months")
        home = c3.selectbox("Home ownership", ["All"] + sorted(df.home_ownership.unique()), key="ln_home",
                            format_func=lambda h: h if h == "All" else h.title())
        min_rate = c4.slider("Minimum interest rate (%)", rmin, rmax, rmin, key="ln_minrate")

    f = df[df.int_rate_pct >= min_rate]
    if purpose != "All": f = f[f.purpose == purpose]
    if term != "All": f = f[f.term_months == term]
    if home != "All": f = f[f.home_ownership == home]
    n = len(f)
    if n == 0:
        st.warning("No loans match these filters.")
        return
    overall = round(100 * f.loan_status.mean(), 1)

    k = st.columns(5)
    with k[0]: kpi("Loans", f"{n:,}")
    with k[1]: kpi("Default rate", f"{overall}%")
    with k[2]: kpi("Defaulted", f"{int(f.loan_status.sum()):,}")
    with k[3]: kpi("Average loan", f"${f.loan_amnt.mean():,.0f}")
    with k[4]: kpi("Average interest rate", f"{f.int_rate_pct.mean():.1f}%")

    g = explore_figs(f, meta, overall)
    rows = [
        [("Outcome split", "Share of the loans in view that defaulted", "donut"),
         ("Default rate by grade", "A = safest, G = riskiest. Dashed line is the overall rate", "grade"),
         ("Default rate by term", "Short against long loans", "term")],
        [("Default rate by purpose", "Share of loans that defaulted in each purpose", "purpose"),
         ("Default rate by grade and term", "Darker means higher. Cells under 30 loans are hidden", "heat"),
         ("Loans by amount", "Stacked area of loans per amount band, by outcome", "area")],
        [("Default rate by DTI", "Debt-to-income band. Dashed line is the overall rate", "dti"),
         ("Default rate by employment length", "Years in the current job. Dashed line is the overall rate", "emp"),
         ("Default rate by income band", "Bubble size is the number of loans", "bubble")],
        [("Default rate by interest rate", "Each bar is an interest-rate band", "rate"),
         ("Default rate by revolving utilisation", "Share of the revolving credit line in use", "util"),
         ("Interest rate vs. DTI", "Each dot is a loan (up to 1,500 shown)", "scatter")],
    ]
    for row in rows:
        for col, (title, sub, key) in zip(st.columns(3), row):
            with col:
                chart(title, sub, g[key], f"ln_{key}")
    chart("Loans by home ownership and verification", "Tile size is loans, colour is default rate", g["tree"], "ln_tree", h=300)
    st.caption("Rates for groups under 30 loans are noisy. Filters apply to every chart and number above.")


def model_tab(m):
    y_test, prob = m["y_test"], m["prob"]
    with st.container(border=True):
        a, b = st.columns([1, 1.4])
        a.markdown("**Decision threshold**")
        a.caption(f"HistGradientBoosting on the cleaned loan data, scored on {m['n_test']:,} held-out loans. "
                  "Lower the threshold to catch more defaults and accept more false alarms.")
        t = b.slider("Threshold", 0.1, 0.9, 0.25, 0.05, key="ln_thr")
    p = (prob >= t).astype(int)
    k = st.columns(4)
    with k[0]: kpi("Accuracy", f"{accuracy_score(y_test, p):.1%}")
    with k[1]: kpi("Precision", f"{precision_score(y_test, p, zero_division=0):.1%}")
    with k[2]: kpi("Recall", f"{recall_score(y_test, p):.1%}")
    with k[3]: kpi("F1", f"{f1_score(y_test, p):.1%}")

    cm = px.imshow(confusion_matrix(y_test, p, labels=[0, 1]), x=["No Default", "Default"], y=["No Default", "Default"], text_auto=True,
                   color_continuous_scale="Blues", labels={"x": "Predicted", "y": "Actual"})
    cm.update_layout(coloraxis_showscale=False)
    roc = px.line(x=m["fpr"], y=m["tpr"], labels={"x": "False positive rate", "y": "True positive rate"})
    roc.update_traces(line_color=BLUE, showlegend=False)
    roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "#b3c0d1"}, name="Random")
    imp = px.bar(x=m["importance"].values, y=m["importance"].index, orientation="h", labels={"x": "Importance (AUC drop)", "y": ""}, color_discrete_sequence=[BLUE])
    bins = np.linspace(0, 1, 26)
    centers = (bins[:-1] + bins[1:]) / 2
    pr = go.Figure()
    for name, val, color, fill in (("No Default", 0, TEAL_RET, "rgba(47,111,176,.35)"), ("Default", 1, RED, "rgba(239,112,121,.45)")):
        counts, _ = np.histogram(prob[y_test == val], bins=bins)
        pr.add_trace(go.Scatter(x=centers, y=counts, name=name, mode="lines", fill="tozeroy",
                                line={"color": color, "width": 2, "shape": "spline"}, fillcolor=fill))
    pr.add_vline(x=t, line_dash="dash", line_color=MUTED)
    pr.update_xaxes(title="Predicted default probability", range=[0, 1])
    pr.update_yaxes(title="Loans")

    c1, c2, c3 = st.columns(3)
    with c1: chart("Confusion matrix", "Actual (rows) against predicted (columns)", cm, "ln_cm")
    with c2: chart("ROC curve", f"ROC-AUC {m['auc']:.3f} (0.5 = random)", roc, "ln_roc")
    with c3: chart("What the model relies on", "Top 10 features by permutation importance (AUC drop)", imp, "ln_imp")
    d1, d2 = st.columns(2)
    with d1: chart("Predicted probabilities", "Test loans per probability bin, by actual outcome. The dashed line is the threshold", pr, "ln_prob")
    with d2: table("Model comparison", "Results from the modelling notebook on the same test split", CMP)


def try_tab(m, df):
    st.markdown("**Try it: enter one loan and get the default probability**")
    st.caption("Fill in the main details, then press Predict. Fields not shown here are filled with typical values from the data.")
    order = [g + str(i) for g in "ABCDEFG" for i in range(1, 6)]
    grades = [g for g in order if g in set(df.sub_grade)]
    with st.form("ln_try_form"):
        a, b, c3 = st.columns(3)
        loan_amnt = a.number_input("Loan amount ($)", 500, 40000, 10000, step=500, key="ln_try_amnt")
        term = b.selectbox("Term", [int(t) for t in sorted(df.term_months.unique())], key="ln_try_term",
                           format_func=lambda t: f"{t} months")
        rate = c3.number_input("Interest rate (%)", 1.0, 40.0, 12.0, step=0.5, key="ln_try_rate")
        sub = a.selectbox("Sub-grade (A1 safest, G5 riskiest)", grades, index=min(8, len(grades) - 1), key="ln_try_sub")
        income = b.number_input("Annual income ($)", 1000, 1000000, 60000, step=1000, key="ln_try_inc")
        dti = c3.number_input("Debt-to-income (DTI)", 0.0, 60.0, 15.0, step=0.5, key="ln_try_dti")
        purpose = a.selectbox("Loan purpose", sorted(df.purpose.unique()), key="ln_try_purpose",
                              format_func=lambda p: p.replace("_", " ").title())
        home = b.selectbox("Home ownership", sorted(df.home_ownership.unique()), key="ln_try_home",
                           format_func=lambda h: h.title())
        verif = c3.selectbox("Verification status", sorted(df.verification_status.unique()), key="ln_try_verif")
        emp = a.number_input("Employment length (years)", 0, 10, 5, key="ln_try_emp")
        util = b.number_input("Revolving utilisation (%)", 0.0, 150.0, 50.0, step=1.0, key="ln_try_util")
        revbal = c3.number_input("Revolving balance ($)", 0, 500000, 10000, step=500, key="ln_try_revbal")
        go_ = st.form_submit_button("Predict")
    if go_:
        row = dict(m["defaults"])
        row.update({"loan_amnt": loan_amnt, "term_months": term, "int_rate_pct": rate, "sub_grade": order.index(sub) + 1,
                    "annual_inc": income, "dti": dti, "purpose": purpose, "home_ownership": home,
                    "verification_status": verif, "emp_length": emp, "revol_util_pct": util, "revol_bal": revbal})
        X_row = pd.DataFrame([row])[m["columns"]]
        st.session_state["ln_try_prob"] = float(m["model"].predict_proba(X_row)[:, 1][0])
    prob = st.session_state.get("ln_try_prob")
    if prob is None:
        return
    thr = 0.25
    left, right = st.columns([1, 1])
    with left:
        show_fig(gauge(prob * 100, "Default probability", thr * 100), "ln_try_gauge")
    with right:
        if prob >= thr:
            st.error("High risk: this loan is likely to DEFAULT.")
        else:
            st.success("Low risk: this loan is likely to be repaid.")
        st.caption(f"Probability: {prob:.1%}. Decision threshold: {thr} (the default in the Predict default tab).")


def show():
    raw, df = load_data()
    meta = {"grades": sorted(df["Grade"].unique()), "terms": sorted(df["term_months"].unique()),
            "purposes": list(df.groupby("purpose")["loan_status"].mean().sort_values().index),
            "heat_max": float(100 * df.groupby(["Grade", "term_months"]).loan_status.mean().max()),
            "tree_max": float(df.groupby(["home_ownership", "verification_status"]).loan_status.mean().max() * 100)}
    hero("Loan default", f"{len(df):,} loans. {df['loan_status'].mean():.1%} defaulted.")
    m = train_model()
    t1, t2, t4, t3 = st.tabs(["Explore", "Predict default", "Try it", "Data preparation"])
    with t1: explore_tab(df, meta)
    with t2: model_tab(m)
    with t4: try_tab(m, df)
    with t3:
        table("Cleaning decisions", "Every check, what it found and what was done", decisions_table(m["n_test"]))
        table("Features and encodings", "No feature uses loan_status. Dropped installment, pub_rec and addr_state.", FEATURES)
    st.caption("Lending Club loan data · Cleaned in loan_EDA_final.ipynb")
