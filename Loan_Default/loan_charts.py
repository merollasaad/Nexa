"""Plotly figure builders, ported from the callbacks in dashboard_final.py. No Streamlit imports."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from loan_core import (AMT_ORDER, DTI_ORDER, INC_ORDER, RATE_ORDER, TARGET, UTIL_ORDER, Evaluation)

BLUE, DARK, TEAL, RED, MUTED = "#2563eb", "#17243a", "#16a6a0", "#ef7079", "#758399"
TEAL_RET, RED_DARK = "#2f6fb0", "#c2410c"
COLORS = {"No Default": TEAL_RET, "Default": RED}


def fmt(fig: go.Figure, h: int = 315) -> go.Figure:
    fig.update_layout(template="plotly_white", height=h, margin={"l": 25, "r": 20, "t": 18, "b": 25},
                      legend={"orientation": "h", "y": -0.22}, colorway=[BLUE, TEAL, RED])
    return fig


# ------------------------------------------------------------------ Explore tab
def explore_view(df: pd.DataFrame, purpose="All", term="All", home="All", min_rate=0.0):
    """KPIs and 13 figures for the filtered loans, or None when no loan matches the filters."""
    # Orders and colour limits come from ALL loans so they stay fixed when a filter changes.
    grades = sorted(df["Grade"].unique())
    terms = sorted(df["term_months"].unique())
    term_labels = [f"{t} months" for t in terms]
    purposes = list(df.groupby("purpose")[TARGET].mean().sort_values().index)
    heat_max = 100 * df.groupby(["Grade", "term_months"])[TARGET].mean().max()
    tree_max = float((df.groupby(["home_ownership", "verification_status"])[TARGET].mean() * 100).max())

    f = df[df["int_rate_pct"] >= min_rate]
    if purpose != "All":
        f = f[f["purpose"] == purpose]
    if term != "All":
        f = f[f["term_months"] == term]
    if home != "All":
        f = f[f["home_ownership"] == home]
    n = len(f)
    if n == 0:
        return None
    defaulted = int(f[TARGET].sum())
    overall = round(100 * f[TARGET].mean(), 1)

    def rates(key, order):
        g = f.groupby(key, observed=False)[TARGET].agg(["mean", "size"]).reindex(order)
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

    # donut
    donut = go.Figure(go.Pie(labels=["No Default", "Default"], values=[n - defaulted, defaulted], hole=0.68, sort=False,
                             direction="clockwise", marker={"colors": [TEAL_RET, RED], "line": {"color": "#fff", "width": 3}},
                             textinfo="none", hovertemplate="%{label}: %{value:,} loans<extra></extra>"))
    donut.add_annotation(text=f"<b>{overall}%</b><br>defaulted", showarrow=False, font={"size": 22})

    # line charts with the overall reference line
    grade_line = line("Grade", grades, "Grade")
    dti_line = line("DTIBand", DTI_ORDER, "Debt-to-income (DTI)")
    emp_line = line("emp_length", list(range(11)), "Employment length (years)")
    util_line = line("UtilBand", UTIL_ORDER, "Revolving utilisation")

    # term bar
    r, c = rates("TermLabel", term_labels)
    term_bar = px.bar(x=term_labels, y=r.values, color_discrete_sequence=[RED], labels={"x": "", "y": "Default rate (%)"}, custom_data=[c.values])
    term_bar.update_traces(hovertemplate="%{y}% default (n=%{customdata[0]:,})<extra></extra>")

    # purpose bar (lowest at the bottom, highest at the top)
    r, c = rates("purpose", purposes)
    purpose_bar = px.bar(y=[p.replace("_", " ").title() for p in purposes], x=r.values, orientation="h",
                         color_discrete_sequence=[RED], labels={"x": "Default rate (%)", "y": ""}, custom_data=[c.values])
    purpose_bar.update_traces(hovertemplate="%{x}% default (n=%{customdata[0]:,})<extra></extra>")

    # heatmap grade x term (cells under 30 loans hidden)
    z, txt = [], []
    for g in grades:
        zr, tr = [], []
        for t in terms:
            m = f[(f["Grade"] == g) & (f["term_months"] == t)]
            if len(m) < 30:
                zr.append(None)
                tr.append("n<30" if len(m) else "-")
            else:
                zr.append(round(m[TARGET].mean() * 100, 1))
                tr.append(f"{m[TARGET].mean() * 100:.1f}%<br>n={len(m):,}")
        z.append(zr)
        txt.append(tr)
    heat = go.Figure(go.Heatmap(z=z, x=term_labels, y=grades, text=txt, texttemplate="%{text}", zmin=0, zmax=heat_max,
                                showscale=False, xgap=3, ygap=3, colorscale=[[0, "#fdf1ea"], [1, RED_DARK]],
                                hovertemplate="Grade %{y}, %{x}: %{z}% default<extra></extra>"))
    heat.update_yaxes(autorange="reversed")

    # loan amount stacked area
    ct = pd.crosstab(f["AmtBand"], f["result"]).reindex(index=AMT_ORDER, columns=["No Default", "Default"]).fillna(0)
    area = go.Figure()
    for name, color, fill in (("No Default", TEAL_RET, "rgba(47,111,176,.55)"), ("Default", RED, "rgba(239,112,121,.65)")):
        area.add_trace(go.Scatter(x=AMT_ORDER, y=ct[name].values, name=name, mode="lines+markers", stackgroup="one",
                                  line={"color": color, "width": 2, "shape": "spline"}, fillcolor=fill))
    area.update_xaxes(title="Loan amount ($)")
    area.update_yaxes(title="Loans")

    # income bubble
    r, c = rates("IncBand", INC_ORDER)
    cn = c.values
    bubble = go.Figure(go.Scatter(x=INC_ORDER, y=r.values, mode="markers",
                                  marker={"size": cn, "sizemode": "area", "sizeref": 2 * max(cn.max(), 1) / (55 ** 2),
                                          "color": "rgba(239,112,121,.55)", "line": {"color": RED, "width": 1.5}},
                                  customdata=cn, hovertemplate="%{x}: %{y}% default (n=%{customdata:,})<extra></extra>"))
    bubble.update_yaxes(title="Default rate (%)", rangemode="tozero")
    bubble.update_xaxes(type="category", title="Annual income")

    # interest-rate band bar
    r, c = rates("RateBand", RATE_ORDER)
    rate_bar = px.bar(x=RATE_ORDER, y=r.values, color_discrete_sequence=[RED], labels={"x": "Interest rate", "y": "Default rate (%)"}, custom_data=[c.values])
    rate_bar.update_traces(hovertemplate="%{y}% default (n=%{customdata[0]:,})<extra></extra>")

    # scatter (up to ~1,500 loans)
    step = max(1, n // 1500)
    sc = f.iloc[::step].sort_values(TARGET)
    scatter = px.scatter(sc, x="int_rate_pct", y="dti", color="result", color_discrete_map=COLORS,
                         category_orders={"result": ["No Default", "Default"]}, hover_data=["purpose", "sub_grade"],
                         labels={"int_rate_pct": "Interest rate (%)", "dti": "Debt-to-income (DTI)", "result": ""})

    # treemap: home ownership > verification status
    tg = f.groupby(["home_ownership", "verification_status"])[TARGET].agg(["sum", "size"]).reset_index()
    ids, labels, parents, values, rate_, text = ["all"], ["All loans"], [""], [0], [overall], [""]
    for h, hdf in tg.groupby("home_ownership"):
        hid = f"h-{h}"
        ids.append(hid)
        labels.append(str(h).title())
        parents.append("all")
        values.append(0)
        rate_.append(round(100 * hdf["sum"].sum() / hdf["size"].sum(), 1))
        text.append("")
        for _, row in hdf.iterrows():
            ids.append(f"{hid}-{row['verification_status']}")
            labels.append(str(row["verification_status"]))
            parents.append(hid)
            values.append(int(row["size"]))
            rate_.append(round(100 * row["sum"] / row["size"], 1))
            text.append(f"<b>{100 * row['sum'] / row['size']:.1f}% default</b><br>{row['verification_status']}<br>{int(row['size']):,} loans")
    tree = go.Figure(go.Treemap(ids=ids, labels=labels, parents=parents, values=values, branchvalues="remainder",
                                customdata=rate_, text=text, textinfo="text",
                                marker={"colors": rate_, "colorscale": [[0, "#fbe9df"], [1, RED_DARK]], "cmin": 0, "cmax": tree_max,
                                        "line": {"width": 2, "color": "#ffffff"}, "showscale": False},
                                root_color="#ffffff", pathbar={"visible": False}, textfont={"size": 14},
                                hovertemplate="%{label}: %{customdata:.1f}% default, %{value:,} loans<extra></extra>"))

    return {
        "kpis": {"loans": f"{n:,}", "default_rate": f"{overall}%", "defaulted": f"{defaulted:,}",
                 "avg_loan": f"${f['loan_amnt'].mean():,.0f}", "avg_rate": f"{f['int_rate_pct'].mean():.1f}%"},
        "figures": {"donut": fmt(donut), "grade_line": grade_line, "term_bar": fmt(term_bar), "purpose_bar": fmt(purpose_bar),
                    "heat": fmt(heat), "area": fmt(area), "dti_line": dti_line, "emp_line": emp_line, "bubble": fmt(bubble),
                    "rate_bar": fmt(rate_bar), "util_line": util_line, "scatter": fmt(scatter), "treemap": fmt(tree, 300)},
    }


# ------------------------------------------------------------------ Model performance tab
def model_figures(ev: Evaluation, threshold: float, confusion: np.ndarray) -> dict:
    cm = px.imshow(confusion, x=["No Default", "Default"], y=["No Default", "Default"], text_auto=True,
                   color_continuous_scale="Blues", labels={"x": "Predicted", "y": "Actual"})
    cm.update_layout(coloraxis_showscale=False)

    tn, fp, fn, tp = confusion.ravel()
    roc = px.line(x=ev.fpr, y=ev.tpr, labels={"x": "False positive rate", "y": "True positive rate"})
    roc.update_traces(line_color=BLUE, showlegend=False)
    roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "#b3c0d1"}, name="Random")
    roc.add_scatter(x=[fp / max(fp + tn, 1)], y=[tp / max(tp + fn, 1)], mode="markers",
                    marker={"size": 11, "color": DARK}, name="Chosen threshold")

    imp = px.bar(x=ev.importance.values, y=list(ev.importance.index), orientation="h",
                 labels={"x": "Importance (AUC drop)", "y": ""}, color_discrete_sequence=[BLUE])

    bins = np.linspace(0, 1, 26)
    centers = (bins[:-1] + bins[1:]) / 2
    prob = go.Figure()
    y = ev.y_test.to_numpy()
    for name, val, color, fill in (("No Default", 0, TEAL_RET, "rgba(47,111,176,.35)"), ("Default", 1, RED, "rgba(239,112,121,.45)")):
        counts, _ = np.histogram(ev.proba[y == val], bins=bins)
        prob.add_trace(go.Scatter(x=centers, y=counts, name=name, mode="lines", fill="tozeroy",
                                  line={"color": color, "width": 2, "shape": "spline"}, fillcolor=fill))
    prob.add_vline(x=threshold, line_dash="dash", line_color=DARK)
    prob.update_xaxes(title="Predicted default probability", range=[0, 1])
    prob.update_yaxes(title="Loans")
    return {"cm": fmt(cm), "roc": fmt(roc), "imp": fmt(imp), "prob": fmt(prob)}


# ------------------------------------------------------------------ Predict tab
def gauge(probability: float, threshold: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=probability * 100, number={"suffix": "%", "valueformat": ".1f"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": RED if probability >= threshold else TEAL},
               "steps": [{"range": [0, threshold * 100], "color": "#e8f3f2"}, {"range": [threshold * 100, 100], "color": "#fde8ea"}],
               "threshold": {"line": {"color": DARK, "width": 3}, "thickness": 0.85, "value": threshold * 100}}))
    fig.update_layout(template="plotly_white", height=230, margin={"l": 25, "r": 25, "t": 25, "b": 5})
    return fig


def batch_histogram(proba, threshold: float) -> go.Figure:
    fig = go.Figure(go.Histogram(x=proba, xbins={"start": 0, "end": 1, "size": 0.04}, marker_color=BLUE, hovertemplate="%{x}: %{y} loans<extra></extra>"))
    fig.add_vline(x=threshold, line_dash="dash", line_color=DARK)
    fig.update_xaxes(title="Predicted default probability", range=[0, 1])
    fig.update_yaxes(title="Loans")
    return fmt(fig, 280)
