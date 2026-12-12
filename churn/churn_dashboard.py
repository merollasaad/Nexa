"""CHURN DASHBOARD (Dash + Plotly), same structure as the classroom classification template.
Install: pip install dash dash-bootstrap-components plotly pandas numpy scikit-learn
Run:     python churn_pipeline.py Churn_Modelling.csv .   (creates the CSVs)  then  python churn_dashboard.py
Open:    http://127.0.0.1:8050
"""
from pathlib import Path
import dash_bootstrap_components as dbc
from dash import Dash, Input, Output, dcc, html
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

HERE = Path(__file__).parent
df = pd.read_csv(HERE / "churn_features_readable.csv")
clusters = pd.read_csv(HERE / "churn_clusters.csv")
profiles = pd.read_csv(HERE / "cluster_profiles.csv").sort_values("churn_rate", ascending=False)
df = df.merge(clusters[["CustomerId", "Cluster", "ClusterName"]], on="CustomerId", how="left", validate="one_to_one")
ml = pd.read_csv(HERE / "churn_model_ready.csv")
log = pd.read_csv(HERE / "decision_log.csv").rename(columns={"issue": "Check", "columns": "Columns", "action": "Action", "reason": "Reason", "rows_affected": "Rows"})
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
    s = df[mask]; return f"{s.Exited.mean():.0%}"
FINDINGS = [
    (pct((df.Age > 50) & (df.Age <= 60)), f"churn at age 51-60, against {pct(df.Age <= 30)} under 31"),
    (pct(df.Geography == "Germany"), f"churn in Germany, against {pct(df.Geography == 'France')} in France"),
    (pct(df.NumOfProducts >= 3), f"churn with 3-4 products, against {pct(df.NumOfProducts == 2)} with two"),
    (pct(df.IsActiveMember == 0), f"churn for inactive members, against {pct(df.IsActiveMember == 1)} for active"),
]

# ---- model: HistGradientBoosting pipeline on the cleaned columns, evaluated on a held-out stratified test set
RAW = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]
CAT, LOGC = ["Geography", "Gender"], ["Balance", "EstimatedSalary"]
def make_pre():
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                              ("log", Pipeline([("log", FunctionTransformer(np.log1p)), ("sc", StandardScaler())]), LOGC),
                              ("num", Pipeline([("sc", StandardScaler())]), [c for c in RAW if c not in CAT + LOGC])], sparse_threshold=0)
HGB_PARAMS = {"learning_rate": 0.05, "max_depth": 3, "max_iter": 250, "min_samples_leaf": 30}
X, y = df[RAW], df["Exited"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model = Pipeline([("pre", make_pre()), ("clf", HistGradientBoostingClassifier(random_state=42, **HGB_PARAMS))]).fit(X_train, y_train)
test_probability = model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, test_probability)
auc = roc_auc_score(y_test, test_probability)
# default threshold: highest value that still catches at least 72% of churners (picked on the training set by 5-fold cross-validation, never on the test set)
TARGET_RECALL = 0.72
_cv = cross_val_predict(model, X_train, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
_p, _r, _t = precision_recall_curve(y_train, _cv)
THR = round(float(max(_t[_r[:-1] >= TARGET_RECALL])), 3)
# permutation importance: drop in test ROC-AUC when one column is shuffled
_pi = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=5, random_state=42, n_jobs=1)
importance = pd.Series(_pi.importances_mean, index=RAW).sort_values().tail(10)
# same two models on raw vs engineered columns (same train/test rows), ROC-AUC on the test set
_Xe = ml.drop(columns="Exited")
def _auc(est, A): return round(roc_auc_score(y_test, est.fit(A.loc[X_train.index], y_train).predict_proba(A.loc[X_test.index])[:, 1]), 3)
CMP = pd.DataFrame([("Logistic regression", _auc(Pipeline([("pre", make_pre()), ("clf", LogisticRegression(max_iter=2000))]), X), _auc(Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))]), _Xe)),
                    ("HistGradientBoosting", round(auc, 3), _auc(HistGradientBoostingClassifier(random_state=42, **HGB_PARAMS), _Xe))], columns=["Model", "Raw columns", "Engineered"])

app = Dash(__name__, external_stylesheets=[dbc.themes.FLATLY]); app.title = "Bank Churn | Dashboard"
BLUE, DARK, TEAL, RED, MUTED = "#2563eb", "#17243a", "#16a6a0", "#ef7079", "#758399"
TEAL_RET, RED_DARK = "#2f6fb0", "#c2410c"
COLORS = {"Retained": TEAL_RET, "Churned": RED}
PANEL = {"background": "#fff", "border": "1px solid #e7edf5", "borderRadius": "18px", "padding": "20px", "height": "100%"}
HERO = {"background": "linear-gradient(115deg,#101f3a,#1d3976 70%,#2755a1)", "borderRadius": "22px", "padding": "35px", "color": "white", "marginBottom": "22px"}

def metric_card(title, vid, accent=BLUE):
    return html.Div([html.Div(style={"width": "31px", "height": "4px", "background": accent, "borderRadius": "8px", "marginBottom": "15px"}),
        html.Div(title, style={"fontSize": "12px", "fontWeight": "700", "textTransform": "uppercase", "color": MUTED}),
        html.H3(id=vid, children="—", style={"fontWeight": "800", "marginTop": "8px", "fontSize": "29px"})], style=PANEL)
def chart_panel(title, sub, gid, h=315):
    return html.Div([html.H5(title, style={"fontWeight": "750", "fontSize": "17px"}), html.P(sub, style={"color": MUTED, "fontSize": "12px"}),
        dcc.Graph(id=gid, style={"height": f"{h}px"}, config={"displayModeBar": False})], style=PANEL)
def fmt(fig):
    fig.update_layout(template="plotly_white", margin={"l": 25, "r": 20, "t": 18, "b": 25}, legend={"orientation": "h", "y": -0.22}, colorway=[BLUE, TEAL, RED])
    return fig

def finding_card(big, text):
    return html.Div([html.Div(big, style={"fontSize": "26px", "fontWeight": "800", "color": RED}), html.Div(text, style={"fontSize": "13px", "color": MUTED})], style=PANEL)
def table_panel(title, sub, frame):
    return html.Div([html.H5(title, style={"fontWeight": "750", "fontSize": "17px"}), html.P(sub, style={"color": MUTED, "fontSize": "12px"}),
        dbc.Table.from_dataframe(frame, striped=False, bordered=False, hover=True, size="sm", responsive=True)], style=PANEL)

explore = html.Div([
    dbc.Row([dbc.Col(finding_card(b, t), lg=3, sm=6, className="mb-3") for b, t in FINDINGS]),
    html.Div(dbc.Row([
        dbc.Col([html.Label("Country", className="fw-bold mb-2"),
                 dcc.Dropdown(id="geo", options=[{"label": "All countries", "value": "All"}] + [{"label": g, "value": g} for g in sorted(df.Geography.unique())], value="All", clearable=False)], md=2),
        dbc.Col([html.Label("Gender", className="fw-bold mb-2"),
                 dcc.Dropdown(id="sex", options=[{"label": "All", "value": "All"}, {"label": "Female", "value": "Female"}, {"label": "Male", "value": "Male"}], value="All", clearable=False)], md=2),
        dbc.Col([html.Label("Membership", className="fw-bold mb-2"),
                 dcc.Dropdown(id="mem", options=[{"label": "All", "value": "All"}, {"label": "Active", "value": 1}, {"label": "Inactive", "value": 0}], value="All", clearable=False)], md=2),
        dbc.Col([html.Label("Segment", className="fw-bold mb-2"),
                 dcc.Dropdown(id="seg", options=[{"label": "All segments", "value": "All"}] + [{"label": n, "value": n} for n in profiles.segment], value="All", clearable=False)], md=3),
        dbc.Col([html.Label("Minimum age", className="fw-bold mb-2"),
                 dcc.Slider(id="age", min=18, max=70, step=1, value=18, marks={i: str(i) for i in range(20, 71, 10)}, tooltip={"placement": "bottom"})], md=3)], align="center"),
        style={**PANEL, "marginBottom": "18px"}),
    dbc.Row([dbc.Col(metric_card("Customers", "n-kpi"), lg=True, sm=6, className="mb-3"),
             dbc.Col(metric_card("Churn rate", "churn-kpi", RED), lg=True, sm=6, className="mb-3"),
             dbc.Col(metric_card("Churned", "chn-kpi", "#a855f7"), lg=True, sm=6, className="mb-3"),
             dbc.Col(metric_card("Average balance", "bal-kpi", TEAL), lg=True, sm=6, className="mb-3"),
             dbc.Col(metric_card("Active members", "act-kpi", "#f6a34d"), lg=True, sm=6, className="mb-3")]),
    dbc.Row([dbc.Col(chart_panel("Outcome split", "Share of the customers in view who left", "donut"), lg=4, className="mb-3"),
             dbc.Col(chart_panel("Churn rate by age group", "Climbs to 56% at age 51-60. Dashed line is the overall rate", "age-line"), lg=4, className="mb-3"),
             dbc.Col(chart_panel("Churn rate by number of products", "One product: 28%. Two: 8%. Three or four: 83% and 100%", "prod-bar"), lg=4, className="mb-3")]),
    dbc.Row([dbc.Col(chart_panel("Churn rate by country", "Germany is double France and Spain", "geo-bar"), lg=4, className="mb-3"),
             dbc.Col(chart_panel("Churn rate by age group and activity", "Inactive customers over 50 leave 82-86% of the time. Darker means higher", "heat"), lg=4, className="mb-3"),
             dbc.Col(chart_panel("Customers by balance", "Stacked area of customers per 25,000 EUR bucket", "bal-area"), lg=4, className="mb-3")]),
    dbc.Row([dbc.Col(chart_panel("Churn rate by tenure", "Flat across 0-10 years, so tenure explains little. Dashed line is the overall rate", "ten-line"), lg=4, className="mb-3"),
             dbc.Col(chart_panel("Churn rate by credit score band", "Bubble size is the number of customers. Poor under 580, Fair 580-669, Good 670-739, V.good 740-799, Excel. 800+. All sit near 20%", "cred-bubble"), lg=4, className="mb-3"),
             dbc.Col(chart_panel("Age vs. balance", "Each dot is a customer (up to 1,500 shown). Most churners are aged 40-65", "scatter"), lg=4, className="mb-3")]),
    dbc.Row([dbc.Col(chart_panel("Customers by country and gender", "Tile size is customers, colour is churn rate. Women churn more in every country", "treemap", h=300), className="mb-3")]),
    html.P("Rates for groups under 30 customers are noisy. Filters apply to every chart and number above.", style={"color": MUTED, "fontSize": "12px"}),
])
model_tab = html.Div([
    html.Div(dbc.Row([dbc.Col([html.H5("Decision threshold", className="fw-bold mb-1"), html.P(f"HistGradientBoosting on the cleaned columns, scored on {len(y_test):,} held-out customers. The slider starts at {THR} (catches about {TARGET_RECALL:.0%} of churners). Lower the threshold to catch more churners and accept more false alarms.", style={"fontSize": "13px", "color": MUTED})], lg=5),
        dbc.Col(dcc.Slider(id="thr", min=0.1, max=0.9, step=0.005, value=THR, marks={0.1: "0.1", 0.3: "0.3", 0.5: "0.5", 0.7: "0.7", 0.9: "0.9"}, tooltip={"placement": "bottom", "always_visible": True}), lg=7, className="pt-3")], align="center"), style={**PANEL, "marginBottom": "18px"}),
    dbc.Row([dbc.Col(metric_card("Accuracy", "acc-kpi"), lg=3, sm=6, className="mb-3"), dbc.Col(metric_card("Precision", "prec-kpi", TEAL), lg=3, sm=6, className="mb-3"),
             dbc.Col(metric_card("Recall", "rec-kpi", "#f6a34d"), lg=3, sm=6, className="mb-3"), dbc.Col(metric_card("F1", "f1-kpi", RED), lg=3, sm=6, className="mb-3")]),
    dbc.Row([dbc.Col(chart_panel("Confusion matrix", "Actual (rows) against predicted (columns)", "cm"), lg=4, className="mb-3"),
             dbc.Col(chart_panel(f"ROC curve", f"ROC-AUC {auc:.3f} (0.5 = random)", "roc"), lg=4, className="mb-3"),
             dbc.Col(chart_panel("What the model relies on", "Permutation importance: drop in ROC-AUC when the column is shuffled", "imp"), lg=4, className="mb-3")]),
    dbc.Row([dbc.Col(chart_panel("Predicted probabilities", "Test-set customers per probability bin, by actual outcome. The vertical dashed line is the threshold", "prob"), lg=6, className="mb-3"),
             dbc.Col(table_panel("Engineered features help simple models", "ROC-AUC on the same test split", CMP), lg=6, className="mb-3")]),
])

# ---- customer segments (K-Means, k=5): built once, they do not depend on the Explore filters
_seg = df.groupby("ClusterName").Exited.agg(["size", "sum"]).reindex(profiles.segment)
_seg["rate"] = 100 * _seg["sum"] / _seg["size"]
_seg["cust_share"] = 100 * _seg["size"] / len(df)
_seg["churn_share"] = 100 * _seg["sum"] / df.Exited.sum()
# 2D view of the clusters: same recipe as the clustering notebook (scale the 4 features, PCA to 2 components)
_pca = PCA(n_components=2, random_state=42).fit(StandardScaler().fit_transform(df[["Age", "Balance", "NumOfProducts", "IsActiveMember"]]))
_P = _pca.transform(StandardScaler().fit_transform(df[["Age", "Balance", "NumOfProducts", "IsActiveMember"]]))
pc = pd.DataFrame({"PC1": _P[:, 0], "PC2": _P[:, 1], "Segment": df.ClusterName.values, "Cluster": df.Cluster.values})
SEG_COLORS = {"Seniors": "#2f6fb0", "Inactive, high balance": "#d9622b", "Inactive, low balance": "#2a9d8f", "Active, high balance": "#8e5ea2", "Active, low balance": "#e0a526"}
pc_s = pc.sample(2500, random_state=2)
seg_pca = px.scatter(pc_s, x="PC1", y="PC2", color="Segment", color_discrete_map=SEG_COLORS, category_orders={"Segment": list(profiles.segment)}, opacity=0.6, labels={"PC1": f"PC1 ({_pca.explained_variance_ratio_[0]:.0%} of variance)", "PC2": f"PC2 ({_pca.explained_variance_ratio_[1]:.0%} of variance)"})
_cen = pc.groupby(["Cluster", "Segment"]).agg(PC1=("PC1", "mean"), PC2=("PC2", "mean")).reset_index()
seg_pca.add_trace(go.Scatter(x=_cen.PC1, y=_cen.PC2, mode="markers+text", text=_cen.Cluster.astype(str), name="Cluster centre", marker={"size": 24, "color": "white", "line": {"color": DARK, "width": 2}}, textfont={"color": DARK, "size": 12},
                             customdata=_cen.Segment, hovertemplate="Cluster %{text}: %{customdata} (centre)<extra></extra>"))
seg_rate = px.bar(x=_seg.rate.round(1), y=_seg.index, orientation="h", color_discrete_sequence=[RED], labels={"x": "Churn rate (%)", "y": ""}, custom_data=[_seg["size"]])
seg_rate.update_traces(hovertemplate="%{x}% churn (n=%{customdata[0]:,})<extra></extra>"); seg_rate.update_yaxes(autorange="reversed")
seg_rate.add_vline(x=100 * df.Exited.mean(), line_dash="dash", line_color=MUTED, line_width=1)
seg_share = go.Figure([go.Bar(name="Customers", y=_seg.index, x=_seg.cust_share.round(1), orientation="h", marker_color=TEAL_RET),
                       go.Bar(name="Churners", y=_seg.index, x=_seg.churn_share.round(1), orientation="h", marker_color=RED)])
seg_share.update_layout(barmode="group", xaxis_title="Share of total (%)"); seg_share.update_yaxes(autorange="reversed")
SEG_TABLE = pd.DataFrame({"Segment": profiles.segment.values,
    "Customers": [f"{int(n):,} ({s:.0%})" for n, s in zip(profiles.customers, profiles.share)],
    "Avg age": profiles.Age.round(0).astype(int).values,
    "Avg balance": [f"{b:,.0f} EUR" for b in profiles.Balance],
    "Products": profiles.NumOfProducts.round(1).values,
    "Active": [f"{a:.0%}" for a in profiles.IsActiveMember],
    "In Germany": [f"{g:.0%}" for g in profiles.Germany],
    "Churn": [f"{c:.1%}" for c in profiles.churn_rate]})
seg_tab = html.Div([
    html.P("Five customer segments found with K-Means on age, balance, number of products and activity. Churn was not used to build them, only to check them afterwards. Figures cover all customers and ignore the Explore filters.", style={"color": MUTED, "fontSize": "13px"}),
    dbc.Row([dbc.Col(finding_card(f"{r:.1f}%", f"churn: {n} ({int(c):,} customers)"), lg=True, sm=6, className="mb-3") for n, r, c in zip(_seg.index, _seg.rate, _seg["size"])]),
    dbc.Row([dbc.Col(html.Div([html.H5("Churn rate by segment", style={"fontWeight": "750", "fontSize": "17px"}), html.P("Dashed line is the overall rate", style={"color": MUTED, "fontSize": "12px"}),
                               dcc.Graph(figure=fmt(seg_rate), style={"height": "315px"}, config={"displayModeBar": False})], style=PANEL), lg=6, className="mb-3"),
             dbc.Col(html.Div([html.H5("Share of customers and of churners", style={"fontWeight": "750", "fontSize": "17px"}), html.P("A segment whose churner share exceeds its customer share loses more than its weight", style={"color": MUTED, "fontSize": "12px"}),
                               dcc.Graph(figure=fmt(seg_share), style={"height": "315px"}, config={"displayModeBar": False})], style=PANEL), lg=6, className="mb-3")]),
    html.Div([html.H5("The clusters in 2D", style={"fontWeight": "750", "fontSize": "17px"}),
              html.P(f"Each dot is a customer (2,500 of {len(df):,} shown), placed by squeezing the four clustering features (age, balance, products, activity) into two axes that keep {_pca.explained_variance_ratio_.sum():.0%} of the variance. Numbered circles are cluster centres. Overlap at the borders is expected: the segments are useful groupings, not sharply separate islands.", style={"color": MUTED, "fontSize": "12px"}),
              dcc.Graph(figure=fmt(seg_pca), style={"height": "420px"}, config={"displayModeBar": False})], style={**PANEL, "marginBottom": "16px"}),
    table_panel("Segment profiles", "Averages per segment, highest churn first", SEG_TABLE),
])
prep_tab = html.Div([
    html.Div(table_panel("Cleaning decisions", "Every check, what it found and what was done", log), style={"marginBottom": "18px"}),
    table_panel("Engineered features", "No feature uses Exited. Dropped RowNumber and Surname (index and personal name).", FEATURES),
])
app.layout = html.Div(dbc.Container([
    html.Div([html.Div("ANALYTICS LAB  /  CLASSIFICATION", style={"fontSize": "12px", "letterSpacing": "2px", "color": "#bcd0ff"}),
              html.H1("Bank customer churn", style={"fontWeight": "800", "fontSize": "36px"}),
              html.P("10,000 customers across France, Germany and Spain. 20.4% left the bank.", style={"color": "#d6e1f5"})], style=HERO),
    dcc.Tabs(id="tabs", value="e", children=[dcc.Tab(label="Explore", value="e", children=explore), dcc.Tab(label="Segments", value="s", children=seg_tab), dcc.Tab(label="Predict churn", value="m", children=model_tab), dcc.Tab(label="Data preparation", value="p", children=prep_tab)]),
], fluid=True, style={"maxWidth": "1260px"}), style={"background": "#f4f7fc", "minHeight": "100vh", "padding": "26px 12px"})

@app.callback(Output("n-kpi", "children"), Output("churn-kpi", "children"), Output("chn-kpi", "children"), Output("bal-kpi", "children"), Output("act-kpi", "children"),
              Output("donut", "figure"), Output("age-line", "figure"), Output("prod-bar", "figure"), Output("geo-bar", "figure"), Output("heat", "figure"),
              Output("bal-area", "figure"), Output("ten-line", "figure"), Output("cred-bubble", "figure"), Output("scatter", "figure"), Output("treemap", "figure"),
              Input("geo", "value"), Input("sex", "value"), Input("mem", "value"), Input("age", "value"), Input("seg", "value"))
def explore_cb(geo, sex, mem, min_age, seg):
    f = df[df.Age >= min_age]
    if geo != "All": f = f[f.Geography == geo]
    if sex != "All": f = f[f.Gender == sex]
    if mem != "All": f = f[f.IsActiveMember == mem]
    if seg != "All": f = f[f.ClusterName == seg]
    n = len(f); churned = int(f.Exited.sum()); overall = round(100 * f.Exited.mean(), 1) if n else 0.0
    AGE = ["18-30", "31-40", "41-50", "51-60", "60+"]
    agrp = f.AgeGroup.astype(str)

    def rates(series, order):
        g = f.groupby(series, observed=False).Exited.agg(["mean", "size"]).reindex(order)
        return (g["mean"] * 100).round(1).fillna(0), g["size"].fillna(0).astype(int)

    # 1 donut
    donut = go.Figure(go.Pie(labels=["Retained", "Churned"], values=[n - churned, churned], hole=0.68, sort=False, direction="clockwise",
                             marker={"colors": [TEAL_RET, RED], "line": {"color": "#fff", "width": 3}}, textinfo="none", hovertemplate="%{label}: %{value:,} customers<extra></extra>"))
    donut.add_annotation(text=f"<b>{overall}%</b><br>churned" if n else "-", showarrow=False, font={"size": 22})
    # 2 and 7 line charts with overall reference
    def line(order, xtitle):
        r, c = rates(agrp if order is AGE else f.Tenure, order)
        fig = go.Figure(go.Scatter(x=[str(o) for o in order], y=r.values, mode="lines+markers", line={"color": RED, "width": 3}, marker={"size": 10, "line": {"color": "#fff", "width": 2}},
                                   customdata=c.values, hovertemplate="%{y}% churn (n=%{customdata:,})<extra></extra>"))
        fig.add_hline(y=overall, line_dash="dash", line_color=MUTED, line_width=1)
        fig.update_yaxes(title="Churn rate (%)", rangemode="tozero"); fig.update_xaxes(title=xtitle, type="category")
        return fmt(fig)
    age_line = line(AGE, "Age group")
    ten_line = line(list(range(11)), "Tenure (years)")
    # 3 products column bar, 4 country horizontal bar
    r, c = rates(f.NumOfProducts, [1, 2, 3, 4])
    prod = px.bar(x=["1", "2", "3", "4"], y=r.values, color_discrete_sequence=[RED], labels={"x": "", "y": "Churn rate (%)"}, custom_data=[c.values])
    prod.update_traces(hovertemplate="%{y}% churn (n=%{customdata[0]:,})<extra></extra>")
    r, c = rates(f.Geography, ["France", "Germany", "Spain"])
    geo_bar = px.bar(y=["France", "Germany", "Spain"], x=r.values, orientation="h", color_discrete_sequence=[RED], labels={"x": "Churn rate (%)", "y": ""}, custom_data=[c.values])
    geo_bar.update_traces(hovertemplate="%{x}% churn (n=%{customdata[0]:,})<extra></extra>"); geo_bar.update_yaxes(autorange="reversed")
    # 5 heatmap age group x activity
    z, txt = [], []
    for lab in AGE:
        zr, tr = [], []
        for act in (0, 1):
            m = f[(agrp == lab) & (f.IsActiveMember == act)]
            if len(m) < 30: zr.append(None); tr.append("n<30" if len(m) else "-")
            else: zr.append(round(m.Exited.mean() * 100, 1)); tr.append(f"{m.Exited.mean()*100:.1f}%<br>n={len(m):,}")
        z.append(zr); txt.append(tr)
    heat = go.Figure(go.Heatmap(z=z, x=["Inactive", "Active"], y=AGE, text=txt, texttemplate="%{text}", zmin=0, zmax=100, showscale=False, xgap=3, ygap=3,
                                colorscale=[[0, "#fdf1ea"], [1, RED_DARK]], hovertemplate="%{y}, %{x}: %{z}% churn<extra></extra>"))
    heat.update_yaxes(autorange="reversed")
    # 6 balance stacked area
    bucket = (np.minimum(f.Balance // 25000, 9) * 25).astype(int).astype(str) + "k"
    labels = [f"{i*25}k" for i in range(10)]
    ct = pd.crosstab(bucket, f.ChurnLabel).reindex(index=labels, columns=["Retained", "Churned"]).fillna(0)
    area = go.Figure()
    for name, color, fillc in (("Retained", TEAL_RET, "rgba(47,111,176,.55)"), ("Churned", RED, "rgba(239,112,121,.65)")):
        area.add_trace(go.Scatter(x=labels, y=ct[name].values, name=name, mode="lines+markers", stackgroup="one", line={"color": color, "width": 2, "shape": "spline"}, fillcolor=fillc))
    area.update_xaxes(title="Balance (EUR, bucket start)"); area.update_yaxes(title="Customers")
    # 8 credit bubble
    cbands = {"Poor": f.CreditScore < 580, "Fair": f.CreditScore.between(580, 669), "Good": f.CreditScore.between(670, 739), "V.good": f.CreditScore.between(740, 799), "Excel.": f.CreditScore >= 800}
    cn = np.array([int(m.sum()) for m in cbands.values()]); cr = np.array([round(100 * f.Exited[m].mean(), 1) if m.any() else 0 for m in cbands.values()])
    bubble = go.Figure(go.Scatter(x=list(cbands), y=cr, mode="markers", marker={"size": cn, "sizemode": "area", "sizeref": 2 * max(cn.max(), 1) / (55 ** 2), "color": "rgba(239,112,121,.55)", "line": {"color": RED, "width": 1.5}},
                                  customdata=cn, hovertemplate="%{x}: %{y}% churn (n=%{customdata:,})<extra></extra>"))
    bubble.update_yaxes(title="Churn rate (%)", range=[0, 40]); bubble.update_xaxes(type="category")
    # 9 scatter
    step = max(1, n // 1500)
    sc = f.iloc[::step].sort_values("Exited")
    sc_fig = px.scatter(sc, x="Age", y="Balance", color="ChurnLabel", color_discrete_map=COLORS, category_orders={"ChurnLabel": ["Retained", "Churned"]}, labels={"Balance": "Balance (EUR)", "ChurnLabel": ""})
    sc_fig.update_xaxes(range=[15, 95])
    # 10 treemap country > gender
    if n:
        tg = f.groupby(["Geography", "Gender"], observed=True).Exited.agg(["churned", "size"] if False else ["sum", "size"]).reset_index()
        ids, labels, parents, values, rate_, text = ["all"], ["All customers"], [""], [0], [overall], [""]
        for geo_name, gdf in tg.groupby("Geography", observed=True):
            gid = f"g-{geo_name}"; ids.append(gid); labels.append(geo_name); parents.append("all"); values.append(0)
            rate_.append(round(100 * gdf["sum"].sum() / gdf["size"].sum(), 1)); text.append("")
            for _, row in gdf.iterrows():
                ids.append(f"{gid}-{row.Gender}"); labels.append(str(row.Gender)); parents.append(gid); values.append(int(row["size"]))
                rate_.append(round(100 * row["sum"] / row["size"], 1)); text.append(f"<b>{100 * row['sum'] / row['size']:.1f}% churn</b><br>{row.Gender}<br>{int(row['size']):,} customers")
        tree = go.Figure(go.Treemap(ids=ids, labels=labels, parents=parents, values=values, branchvalues="remainder", customdata=rate_, text=text, textinfo="text",
                                    marker={"colors": rate_, "colorscale": [[0, "#fbe9df"], [1, RED_DARK]], "cmin": 0, "cmax": 40, "line": {"width": 2, "color": "#ffffff"}, "showscale": False},
                                    root_color="#ffffff", pathbar={"visible": False}, textfont={"size": 14},
                                    hovertemplate="%{label}: %{customdata:.1f}% churn, %{value:,} customers<extra></extra>"))
    else:
        tree = go.Figure()
    return (f"{n:,}", f"{overall}%" if n else "-", f"{churned:,}", f"{f.Balance.mean():,.0f} EUR" if n else "-", f"{f.IsActiveMember.mean():.0%}" if n else "-",
            fmt(donut), age_line, fmt(prod), fmt(geo_bar), fmt(heat), fmt(area), ten_line, fmt(bubble), fmt(sc_fig), fmt(tree))

@app.callback(Output("acc-kpi", "children"), Output("prec-kpi", "children"), Output("rec-kpi", "children"), Output("f1-kpi", "children"),
              Output("cm", "figure"), Output("roc", "figure"), Output("imp", "figure"), Output("prob", "figure"), Input("thr", "value"))
def model_cb(t):
    p = (test_probability >= t).astype(int)
    cm = px.imshow(confusion_matrix(y_test, p, labels=[0, 1]), x=["Retained", "Churned"], y=["Retained", "Churned"], text_auto=True, color_continuous_scale="Blues", labels={"x": "Predicted", "y": "Actual"})
    cm.update_layout(coloraxis_showscale=False)
    roc = px.line(x=fpr, y=tpr, labels={"x": "False positive rate", "y": "True positive rate"}); roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "#b3c0d1"}, name="Random")
    imp = px.bar(x=importance.values, y=importance.index, orientation="h", labels={"x": "Drop in ROC-AUC", "y": ""}, color_discrete_sequence=[BLUE])
    bins = np.linspace(0, 1, 26); centers = (bins[:-1] + bins[1:]) / 2
    pr = go.Figure()
    for name, val, color, fillc in (("Retained", 0, TEAL_RET, "rgba(47,111,176,.35)"), ("Churned", 1, RED, "rgba(239,112,121,.45)")):
        counts, _ = np.histogram(test_probability[(y_test == val).to_numpy()], bins=bins)
        pr.add_trace(go.Scatter(x=centers, y=counts, name=name, mode="lines", fill="tozeroy", line={"color": color, "width": 2, "shape": "spline"}, fillcolor=fillc))
    pr.add_vline(x=t, line_dash="dash", line_color="#17243a")
    pr.update_xaxes(title="Predicted churn probability", range=[0, 1]); pr.update_yaxes(title="Customers")
    return (f"{accuracy_score(y_test, p):.1%}", f"{precision_score(y_test, p, zero_division=0):.1%}", f"{recall_score(y_test, p):.1%}", f"{f1_score(y_test, p):.1%}", fmt(cm), fmt(roc), fmt(imp), fmt(pr))

if __name__ == "__main__":
    app.run(debug=False, port=8050)
