from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from ui_common import (BLUE, DARK, MUTED, ORANGE, PURPLE, RED, RED_DARK, TEAL, TEAL_RET,
                       chart, finding, fmt, gauge, hero, kpi, show_fig, table)

HERE = Path(__file__).parent
RAW = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]
CAT, LOGC = ["Geography", "Gender"], ["Balance", "EstimatedSalary"]
HGB_PARAMS = {"learning_rate": 0.05, "max_depth": 3, "max_iter": 250, "min_samples_leaf": 30}
TARGET_RECALL = 0.72
AGE = ["18-30", "31-40", "41-50", "51-60", "60+"]
COLORS = {"Retained": TEAL_RET, "Churned": RED}
SEG_COLORS = {"Seniors": "#2f6fb0", "Inactive, high balance": "#d9622b", "Inactive, low balance": "#2a9d8f",
              "Active, high balance": "#8e5ea2", "Active, low balance": "#e0a526"}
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


# ---------------------------------------------------------------- data (cached)
@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_csv(HERE / "churn_features_readable.csv")
    clusters = pd.read_csv(HERE / "churn_clusters.csv")
    profiles = pd.read_csv(HERE / "cluster_profiles.csv").sort_values("churn_rate", ascending=False)
    df = df.merge(clusters[["CustomerId", "Cluster", "ClusterName"]], on="CustomerId", how="left", validate="one_to_one")
    ml = pd.read_csv(HERE / "churn_model_ready.csv")
    log = pd.read_csv(HERE / "decision_log.csv").rename(columns={"issue": "Check", "columns": "Columns", "action": "Action",
                                                                  "reason": "Reason", "rows_affected": "Rows"})
    return df, profiles, ml, log


def _pct(df, mask):
    return f"{df[mask].Exited.mean():.0%}"


def findings(df):
    return [
        (_pct(df, (df.Age > 50) & (df.Age <= 60)), f"churn at age 51-60, against {_pct(df, df.Age <= 30)} under 31"),
        (_pct(df, df.Geography == "Germany"), f"churn in Germany, against {_pct(df, df.Geography == 'France')} in France"),
        (_pct(df, df.NumOfProducts >= 3), f"churn with 3-4 products, against {_pct(df, df.NumOfProducts == 2)} with two"),
        (_pct(df, df.IsActiveMember == 0), f"churn for inactive members, against {_pct(df, df.IsActiveMember == 1)} for active"),
    ]


def make_pre():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("log", Pipeline([("log", FunctionTransformer(np.log1p)), ("sc", StandardScaler())]), LOGC),
        ("num", Pipeline([("sc", StandardScaler())]), [c for c in RAW if c not in CAT + LOGC])], sparse_threshold=0)


@st.cache_resource(show_spinner="Training the churn model (first time only, about a minute)...")
def train_model():
    df, profiles, ml, log = load_data()
    X, y = df[RAW], df["Exited"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = Pipeline([("pre", make_pre()), ("clf", HistGradientBoostingClassifier(random_state=42, **HGB_PARAMS))]).fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc = roc_auc_score(y_test, prob)
    cv = cross_val_predict(model, X_train, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
    p, r, t = precision_recall_curve(y_train, cv)
    thr = round(float(max(t[r[:-1] >= TARGET_RECALL])), 3)
    pi = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=5, random_state=42, n_jobs=1)
    importance = pd.Series(pi.importances_mean, index=RAW).sort_values().tail(10)
    Xe = ml.drop(columns="Exited")

    def _auc(est, A):
        return round(roc_auc_score(y_test, est.fit(A.loc[X_train.index], y_train).predict_proba(A.loc[X_test.index])[:, 1]), 3)

    cmp_ = pd.DataFrame([
        ("Logistic regression",
         _auc(Pipeline([("pre", make_pre()), ("clf", LogisticRegression(max_iter=2000))]), X),
         _auc(Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))]), Xe)),
        ("HistGradientBoosting", round(auc, 3), _auc(HistGradientBoostingClassifier(random_state=42, **HGB_PARAMS), Xe)),
    ], columns=["Model", "Raw columns", "Engineered"])
    return {"model": model, "y_test": y_test.to_numpy(), "prob": prob, "fpr": fpr, "tpr": tpr, "auc": auc, "thr": thr,
            "importance": importance, "cmp": cmp_}


@st.cache_resource(show_spinner=False)
def build_segments():
    df, profiles, ml, log = load_data()
    seg = df.groupby("ClusterName").Exited.agg(["size", "sum"]).reindex(profiles.segment)
    seg["rate"] = 100 * seg["sum"] / seg["size"]
    seg["cust_share"] = 100 * seg["size"] / len(df)
    seg["churn_share"] = 100 * seg["sum"] / df.Exited.sum()
    cols = ["Age", "Balance", "NumOfProducts", "IsActiveMember"]
    Z = StandardScaler().fit_transform(df[cols])
    pca = PCA(n_components=2, random_state=42).fit(Z)
    P = pca.transform(Z)
    pc = pd.DataFrame({"PC1": P[:, 0], "PC2": P[:, 1], "Segment": df.ClusterName.values, "Cluster": df.Cluster.values})
    ev = pca.explained_variance_ratio_
    pca_fig = px.scatter(pc.sample(2500, random_state=2), x="PC1", y="PC2", color="Segment", color_discrete_map=SEG_COLORS,
                         category_orders={"Segment": list(profiles.segment)}, opacity=0.6,
                         labels={"PC1": f"PC1 ({ev[0]:.0%} of variance)", "PC2": f"PC2 ({ev[1]:.0%} of variance)"})
    cen = pc.groupby(["Cluster", "Segment"]).agg(PC1=("PC1", "mean"), PC2=("PC2", "mean")).reset_index()
    pca_fig.add_trace(go.Scatter(x=cen.PC1, y=cen.PC2, mode="markers+text", text=cen.Cluster.astype(str), name="Cluster centre",
                                 marker={"size": 24, "color": "white", "line": {"color": DARK, "width": 2}},
                                 textfont={"color": DARK, "size": 12}, customdata=cen.Segment,
                                 hovertemplate="Cluster %{text}: %{customdata} (centre)<extra></extra>"))
    rate_fig = px.bar(x=seg.rate.round(1), y=seg.index, orientation="h", color_discrete_sequence=[RED],
                      labels={"x": "Churn rate (%)", "y": ""}, custom_data=[seg["size"]])
    rate_fig.update_traces(hovertemplate="%{x}% churn (n=%{customdata[0]:,})<extra></extra>")
    rate_fig.update_yaxes(autorange="reversed")
    rate_fig.add_vline(x=100 * df.Exited.mean(), line_dash="dash", line_color=MUTED, line_width=1)
    share_fig = go.Figure([go.Bar(name="Customers", y=seg.index, x=seg.cust_share.round(1), orientation="h", marker_color=TEAL_RET),
                           go.Bar(name="Churners", y=seg.index, x=seg.churn_share.round(1), orientation="h", marker_color=RED)])
    share_fig.update_layout(barmode="group", xaxis_title="Share of total (%)")
    share_fig.update_yaxes(autorange="reversed")
    tab = pd.DataFrame({
        "Segment": profiles.segment.values,
        "Customers": [f"{int(n):,} ({s:.0%})" for n, s in zip(profiles.customers, profiles.share)],
        "Avg age": profiles.Age.round(0).astype(int).values,
        "Avg balance": [f"{b:,.0f} EUR" for b in profiles.Balance],
        "Products": profiles.NumOfProducts.round(1).values,
        "Active": [f"{a:.0%}" for a in profiles.IsActiveMember],
        "In Germany": [f"{g:.0%}" for g in profiles.Germany],
        "Churn": [f"{c:.1%}" for c in profiles.churn_rate]})
    return {"seg": seg, "rate": rate_fig, "share": share_fig, "pca": pca_fig, "table": tab, "var": float(ev.sum())}


# ---------------------------------------------------------------- explore figures
def _rates(f, key, order):
    g = f.groupby(key, observed=False).Exited.agg(["mean", "size"]).reindex(order)
    return (g["mean"] * 100).round(1).fillna(0), g["size"].fillna(0).astype(int)


def _line(f, key, order, xtitle, overall):
    r, c = _rates(f, key, order)
    fig = go.Figure(go.Scatter(x=[str(o) for o in order], y=r.values, mode="lines+markers", line={"color": RED, "width": 3},
                               marker={"size": 10, "line": {"color": "#fff", "width": 2}}, customdata=c.values,
                               hovertemplate="%{y}% churn (n=%{customdata:,})<extra></extra>"))
    fig.add_hline(y=overall, line_dash="dash", line_color=MUTED, line_width=1)
    fig.update_yaxes(title="Churn rate (%)", rangemode="tozero")
    fig.update_xaxes(title=xtitle, type="category")
    return fig


def explore_figs(f, overall):
    n, churned = len(f), int(f.Exited.sum())
    f = f.assign(AgeGroup=f.AgeGroup.astype(str))
    out = {}
    donut = go.Figure(go.Pie(labels=["Retained", "Churned"], values=[n - churned, churned], hole=0.68, sort=False, direction="clockwise",
                             marker={"colors": [TEAL_RET, RED], "line": {"color": "#fff", "width": 3}}, textinfo="none",
                             hovertemplate="%{label}: %{value:,} customers<extra></extra>"))
    donut.add_annotation(text=f"<b>{overall}%</b><br>churned", showarrow=False, font={"size": 22})
    out["donut"] = donut
    out["age"] = _line(f, "AgeGroup", AGE, "Age group", overall)
    out["ten"] = _line(f, "Tenure", list(range(11)), "Tenure (years)", overall)

    r, c = _rates(f, "NumOfProducts", [1, 2, 3, 4])
    prod = px.bar(x=["1", "2", "3", "4"], y=r.values, color_discrete_sequence=[RED], labels={"x": "", "y": "Churn rate (%)"}, custom_data=[c.values])
    prod.update_traces(hovertemplate="%{y}% churn (n=%{customdata[0]:,})<extra></extra>")
    out["prod"] = prod

    r, c = _rates(f, "Geography", ["France", "Germany", "Spain"])
    geo = px.bar(y=["France", "Germany", "Spain"], x=r.values, orientation="h", color_discrete_sequence=[RED],
                 labels={"x": "Churn rate (%)", "y": ""}, custom_data=[c.values])
    geo.update_traces(hovertemplate="%{x}% churn (n=%{customdata[0]:,})<extra></extra>")
    geo.update_yaxes(autorange="reversed")
    out["geo"] = geo

    z, txt = [], []
    for lab in AGE:
        zr, tr = [], []
        for act in (0, 1):
            m = f[(f.AgeGroup == lab) & (f.IsActiveMember == act)]
            if len(m) < 30:
                zr.append(None); tr.append("n<30" if len(m) else "-")
            else:
                zr.append(round(m.Exited.mean() * 100, 1)); tr.append(f"{m.Exited.mean() * 100:.1f}%<br>n={len(m):,}")
        z.append(zr); txt.append(tr)
    heat = go.Figure(go.Heatmap(z=z, x=["Inactive", "Active"], y=AGE, text=txt, texttemplate="%{text}", zmin=0, zmax=100, showscale=False,
                                xgap=3, ygap=3, colorscale=[[0, "#fdf1ea"], [1, RED_DARK]],
                                hovertemplate="%{y}, %{x}: %{z}% churn<extra></extra>"))
    heat.update_yaxes(autorange="reversed")
    out["heat"] = heat

    labels = [f"{i * 25}k" for i in range(10)]
    bucket = (np.minimum(f.Balance // 25000, 9) * 25).astype(int).astype(str) + "k"
    ct = pd.crosstab(bucket, f.ChurnLabel).reindex(index=labels, columns=["Retained", "Churned"]).fillna(0)
    area = go.Figure()
    for name, color, fillc in (("Retained", TEAL_RET, "rgba(47,111,176,.55)"), ("Churned", RED, "rgba(239,112,121,.65)")):
        area.add_trace(go.Scatter(x=labels, y=ct[name].values, name=name, mode="lines+markers", stackgroup="one",
                                  line={"color": color, "width": 2, "shape": "spline"}, fillcolor=fillc))
    area.update_xaxes(title="Balance (EUR, bucket start)")
    area.update_yaxes(title="Customers")
    out["area"] = area

    cb = {"Poor": f.CreditScore < 580, "Fair": f.CreditScore.between(580, 669), "Good": f.CreditScore.between(670, 739),
          "V.good": f.CreditScore.between(740, 799), "Excel.": f.CreditScore >= 800}
    cn = np.array([int(m.sum()) for m in cb.values()])
    cr = np.array([round(100 * f.Exited[m].mean(), 1) if m.any() else 0 for m in cb.values()])
    bubble = go.Figure(go.Scatter(x=list(cb), y=cr, mode="markers",
                                  marker={"size": cn, "sizemode": "area", "sizeref": 2 * max(cn.max(), 1) / (55 ** 2),
                                          "color": "rgba(239,112,121,.55)", "line": {"color": RED, "width": 1.5}},
                                  customdata=cn, hovertemplate="%{x}: %{y}% churn (n=%{customdata:,})<extra></extra>"))
    bubble.update_yaxes(title="Churn rate (%)", range=[0, 40])
    bubble.update_xaxes(type="category")
    out["bubble"] = bubble

    step = max(1, n // 1500)
    sc = f.iloc[::step].sort_values("Exited")
    sc_fig = px.scatter(sc, x="Age", y="Balance", color="ChurnLabel", color_discrete_map=COLORS,
                        category_orders={"ChurnLabel": ["Retained", "Churned"]}, labels={"Balance": "Balance (EUR)", "ChurnLabel": ""})
    sc_fig.update_xaxes(range=[15, 95])
    out["scatter"] = sc_fig

    tg = f.groupby(["Geography", "Gender"], observed=True).Exited.agg(["sum", "size"]).reset_index()
    ids, lbl, parents, values, rate_, text = ["all"], ["All customers"], [""], [0], [overall], [""]
    for geo_name, gdf in tg.groupby("Geography", observed=True):
        gid = f"g-{geo_name}"
        ids.append(gid); lbl.append(geo_name); parents.append("all"); values.append(0)
        rate_.append(round(100 * gdf["sum"].sum() / gdf["size"].sum(), 1)); text.append("")
        for _, row in gdf.iterrows():
            ids.append(f"{gid}-{row.Gender}"); lbl.append(str(row.Gender)); parents.append(gid); values.append(int(row["size"]))
            rate_.append(round(100 * row["sum"] / row["size"], 1))
            text.append(f"<b>{100 * row['sum'] / row['size']:.1f}% churn</b><br>{row.Gender}<br>{int(row['size']):,} customers")
    out["tree"] = go.Figure(go.Treemap(ids=ids, labels=lbl, parents=parents, values=values, branchvalues="remainder", customdata=rate_,
                                       text=text, textinfo="text",
                                       marker={"colors": rate_, "colorscale": [[0, "#fbe9df"], [1, RED_DARK]], "cmin": 0, "cmax": 40,
                                               "line": {"width": 2, "color": "#ffffff"}, "showscale": False},
                                       root_color="#ffffff", pathbar={"visible": False}, textfont={"size": 14},
                                       hovertemplate="%{label}: %{customdata:.1f}% churn, %{value:,} customers<extra></extra>"))
    return out


# ---------------------------------------------------------------- tabs
def explore_tab(df, profiles):
    for c, (b, t) in zip(st.columns(4), findings(df)):
        with c:
            finding(b, t)
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1.4, 1.6])
        geo = c1.selectbox("Country", ["All"] + sorted(df.Geography.unique()), key="ch_geo")
        sex = c2.selectbox("Gender", ["All", "Female", "Male"], key="ch_sex")
        mem = c3.selectbox("Membership", ["All", "Active", "Inactive"], key="ch_mem")
        seg = c4.selectbox("Segment", ["All"] + list(profiles.segment), key="ch_seg")
        min_age = c5.slider("Minimum age", 18, 70, 18, key="ch_age")

    f = df[df.Age >= min_age]
    if geo != "All": f = f[f.Geography == geo]
    if sex != "All": f = f[f.Gender == sex]
    if mem != "All": f = f[f.IsActiveMember == (1 if mem == "Active" else 0)]
    if seg != "All": f = f[f.ClusterName == seg]
    n = len(f)
    if n == 0:
        st.warning("No customers match these filters.")
        return
    overall = round(100 * f.Exited.mean(), 1)

    k = st.columns(5)
    with k[0]: kpi("Customers", f"{n:,}")
    with k[1]: kpi("Churn rate", f"{overall}%")
    with k[2]: kpi("Churned", f"{int(f.Exited.sum()):,}")
    with k[3]: kpi("Average balance", f"{f.Balance.mean():,.0f} EUR")
    with k[4]: kpi("Active members", f"{f.IsActiveMember.mean():.0%}")

    g = explore_figs(f, overall)
    rows = [
        [("Outcome split", "Share of the customers in view who left", "donut"),
         ("Churn rate by age group", "Climbs to 56% at age 51-60. Dashed line is the overall rate", "age"),
         ("Churn rate by number of products", "One product: 28%. Two: 8%. Three or four: 83% and 100%", "prod")],
        [("Churn rate by country", "Germany is double France and Spain", "geo"),
         ("Churn rate by age group and activity", "Inactive customers over 50 leave 82-86% of the time. Darker means higher", "heat"),
         ("Customers by balance", "Stacked area of customers per 25,000 EUR bucket", "area")],
        [("Churn rate by tenure", "Flat across 0-10 years, so tenure explains little. Dashed line is the overall rate", "ten"),
         ("Churn rate by credit score band", "Bubble size is the number of customers. All sit near 20%", "bubble"),
         ("Age vs. balance", "Each dot is a customer (up to 1,500 shown). Most churners are aged 40-65", "scatter")],
    ]
    for row in rows:
        for col, (title, sub, key) in zip(st.columns(3), row):
            with col:
                chart(title, sub, g[key], f"ch_{key}")
    chart("Customers by country and gender", "Tile size is customers, colour is churn rate. Women churn more in every country", g["tree"], "ch_tree", h=300)
    st.caption("Rates for groups under 30 customers are noisy. Filters apply to every chart and number above.")


def segments_tab(df):
    s = build_segments()
    st.caption("Five customer segments found with K-Means on age, balance, number of products and activity. Churn was not used to build them, "
               "only to check them afterwards. Figures cover all customers and ignore the Explore filters.")
    seg = s["seg"]
    for c, (name, r, size) in zip(st.columns(len(seg)), zip(seg.index, seg.rate, seg["size"])):
        with c:
            finding(f"{r:.1f}%", f"churn: {name} ({int(size):,} customers)")
    a, b = st.columns(2)
    with a:
        chart("Churn rate by segment", "Dashed line is the overall rate", s["rate"], "ch_seg_rate")
    with b:
        chart("Share of customers and of churners", "A segment whose churner share exceeds its customer share loses more than its weight", s["share"], "ch_seg_share")
    chart("The clusters in 2D",
          f"Each dot is a customer (2,500 of {len(df):,} shown), placed by squeezing the four clustering features into two axes that keep "
          f"{s['var']:.0%} of the variance. Numbered circles are cluster centres.", s["pca"], "ch_seg_pca", h=420)
    table("Segment profiles", "Averages per segment, highest churn first", s["table"])


def model_tab(m):
    y_test, prob, thr0 = m["y_test"], m["prob"], m["thr"]
    with st.container(border=True):
        a, b = st.columns([1, 1.4])
        a.markdown("**Decision threshold**")
        a.caption(f"HistGradientBoosting on the cleaned columns, scored on {len(y_test):,} held-out customers. The slider starts at {thr0} "
                  f"(catches about {TARGET_RECALL:.0%} of churners). Lower it to catch more churners and accept more false alarms.")
        t = b.slider("Threshold", 0.1, 0.9, float(thr0), 0.005, key="ch_thr")
    p = (prob >= t).astype(int)
    k = st.columns(4)
    with k[0]: kpi("Accuracy", f"{accuracy_score(y_test, p):.1%}")
    with k[1]: kpi("Precision", f"{precision_score(y_test, p, zero_division=0):.1%}")
    with k[2]: kpi("Recall", f"{recall_score(y_test, p):.1%}")
    with k[3]: kpi("F1", f"{f1_score(y_test, p):.1%}")

    cm = px.imshow(confusion_matrix(y_test, p, labels=[0, 1]), x=["Retained", "Churned"], y=["Retained", "Churned"], text_auto=True,
                   color_continuous_scale="Blues", labels={"x": "Predicted", "y": "Actual"})
    cm.update_layout(coloraxis_showscale=False)
    roc = px.line(x=m["fpr"], y=m["tpr"], labels={"x": "False positive rate", "y": "True positive rate"})
    roc.update_traces(line_color=BLUE, showlegend=False)
    roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "#b3c0d1"}, name="Random")
    imp = px.bar(x=m["importance"].values, y=m["importance"].index, orientation="h", labels={"x": "Drop in ROC-AUC", "y": ""}, color_discrete_sequence=[BLUE])
    bins = np.linspace(0, 1, 26)
    centers = (bins[:-1] + bins[1:]) / 2
    pr = go.Figure()
    for name, val, color, fillc in (("Retained", 0, TEAL_RET, "rgba(47,111,176,.35)"), ("Churned", 1, RED, "rgba(239,112,121,.45)")):
        counts, _ = np.histogram(prob[y_test == val], bins=bins)
        pr.add_trace(go.Scatter(x=centers, y=counts, name=name, mode="lines", fill="tozeroy",
                                line={"color": color, "width": 2, "shape": "spline"}, fillcolor=fillc))
    pr.add_vline(x=t, line_dash="dash", line_color=MUTED)
    pr.update_xaxes(title="Predicted churn probability", range=[0, 1])
    pr.update_yaxes(title="Customers")

    c1, c2, c3 = st.columns(3)
    with c1: chart("Confusion matrix", "Actual (rows) against predicted (columns)", cm, "ch_cm")
    with c2: chart("ROC curve", f"ROC-AUC {m['auc']:.3f} (0.5 = random)", roc, "ch_roc")
    with c3: chart("What the model relies on", "Permutation importance: drop in ROC-AUC when the column is shuffled", imp, "ch_imp")
    d1, d2 = st.columns(2)
    with d1: chart("Predicted probabilities", "Test-set customers per probability bin, by actual outcome. Dashed line is the threshold", pr, "ch_prob")
    with d2: table("Engineered features help simple models", "ROC-AUC on the same test split", m["cmp"])


def try_tab(m, df):
    st.markdown("**Try it: enter one customer and get the churn probability**")
    st.caption("Fill in the customer's details, then press Predict. Uses the same model as the Predict churn tab.")
    with st.form("ch_try_form"):
        a, b, c3 = st.columns(3)
        credit = a.number_input("Credit score", 300, 900, 650, key="ch_try_credit")
        geo = b.selectbox("Country", sorted(df.Geography.unique()), key="ch_try_geo")
        gender = c3.selectbox("Gender", ["Female", "Male"], key="ch_try_gender")
        age = a.number_input("Age", 18, 100, 40, key="ch_try_age")
        tenure = b.number_input("Tenure (years)", 0, 10, 5, key="ch_try_tenure")
        balance = c3.number_input("Balance (EUR)", 0.0, 300000.0, 80000.0, step=1000.0, key="ch_try_balance")
        products = a.selectbox("Number of products", [1, 2, 3, 4], key="ch_try_products")
        card = b.selectbox("Has credit card", ["Yes", "No"], key="ch_try_card")
        active = c3.selectbox("Active member", ["Yes", "No"], key="ch_try_active")
        salary = a.number_input("Estimated salary (EUR)", 0.0, 300000.0, 100000.0, step=1000.0, key="ch_try_salary")
        go_ = st.form_submit_button("Predict")
    if go_:
        row = pd.DataFrame([{"CreditScore": credit, "Geography": geo, "Gender": gender, "Age": age, "Tenure": tenure,
                             "Balance": balance, "NumOfProducts": products, "HasCrCard": int(card == "Yes"),
                             "IsActiveMember": int(active == "Yes"), "EstimatedSalary": salary}])[RAW]
        st.session_state["ch_try_prob"] = float(m["model"].predict_proba(row)[:, 1][0])
    prob = st.session_state.get("ch_try_prob")
    if prob is None:
        return
    thr = m["thr"]
    left, right = st.columns([1, 1])
    with left:
        show_fig(gauge(prob * 100, "Churn probability", thr * 100), "ch_try_gauge")
    with right:
        if prob >= thr:
            st.error("High risk: this customer is likely to LEAVE the bank.")
        else:
            st.success("Low risk: this customer is likely to STAY.")
        st.caption(f"Probability: {prob:.1%}. Decision threshold: {thr} (same as the Predict churn tab).")


def show():
    df, profiles, ml, log = load_data()
    hero("Bank customer churn", f"{len(df):,} customers across France, Germany and Spain. {df.Exited.mean():.1%} left the bank.")
    m = train_model()
    t1, t2, t3, t5, t4 = st.tabs(["Explore", "Segments", "Predict churn", "Try it", "Data preparation"])
    with t1: explore_tab(df, profiles)
    with t2: segments_tab(df)
    with t3: model_tab(m)
    with t5: try_tab(m, df)
    with t4:
        table("Cleaning decisions", "Every check, what it found and what was done", log)
        table("Engineered features", "No feature uses Exited. Dropped RowNumber and Surname (index and personal name).", FEATURES)
