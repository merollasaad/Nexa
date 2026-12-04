"""Loan default dashboard + predictor (Streamlit).

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import streamlit as st

import loan_charts as charts
import loan_core as core
import loan_tables as tables

st.set_page_config(page_title="Loan default | Dashboard", page_icon="💳", layout="wide")

PLOT_CONFIG = {"displayModeBar": False}
CSS = """
<style>
.hero{background:linear-gradient(115deg,#101f3a,#1d3976 70%,#2755a1);border-radius:18px;padding:26px 30px;margin-bottom:18px}
.hero .eyebrow{font-size:12px;letter-spacing:2px;color:#bcd0ff}
.hero .title{font-size:34px;font-weight:800;color:#fff;line-height:1.2;margin:4px 0 6px}
.hero .sub{color:#d6e1f5}
.finding{background:#fff;border:1px solid #e7edf5;border-radius:14px;padding:14px 18px;height:100%}
.finding .big{font-size:26px;font-weight:800;color:#ef7079}
.finding .txt{font-size:13px;color:#758399}
</style>
"""

# --------------------------------------------------------------------------- cached loaders
@st.cache_resource(show_spinner="Loading model...")
def get_bundle() -> core.ModelBundle:
    return core.load_bundle()


@st.cache_data(show_spinner="Loading data...")
def get_data() -> pd.DataFrame:
    return core.load_data()


@st.cache_data(show_spinner="Scoring the held-out loans...")
def get_evaluation() -> core.Evaluation:
    return core.evaluate(get_bundle(), get_data())


@st.cache_data(show_spinner=False)
def get_ranges() -> dict:
    return core.training_ranges(get_data(), get_bundle())


@st.cache_data(show_spinner=False)
def explore_cached(purpose, term, home, min_rate):
    return charts.explore_view(get_data(), purpose, term, home, min_rate)


# --------------------------------------------------------------------------- small UI helpers
def panel(title: str, sub: str, fig, key: str) -> None:
    st.markdown(f"**{title}**")
    st.caption(sub)
    st.plotly_chart(fig, key=key, theme=None, config=PLOT_CONFIG)


def pretty(value: str) -> str:
    return str(value).replace("_", " ").title()


def int_field(box, label, col, ranges, defaults, step=1, disabled=False):
    lo, hi = math.floor(ranges[col][0]), math.ceil(ranges[col][1])
    val = min(max(int(round(defaults[col])), lo), hi)
    return box.number_input(label, min_value=lo, max_value=hi, value=val, step=step, key=f"in_{col}", disabled=disabled)


def float_field(box, label, col, ranges, defaults, step=0.1):
    lo, hi = float(math.floor(ranges[col][0])), float(math.ceil(ranges[col][1]))
    val = min(max(float(defaults[col]), lo), hi)
    return box.number_input(label, min_value=lo, max_value=hi, value=val, step=step, format="%.2f", key=f"in_{col}")


# --------------------------------------------------------------------------- sidebar
def render_sidebar(bundle: core.ModelBundle, checks: list) -> float:
    sb = st.sidebar
    sb.header("Decision threshold")
    custom = sb.checkbox(f"Override trained threshold ({bundle.threshold:.3f})", value=False, key="thr_custom")
    if custom:
        threshold = sb.slider("Flag as default when probability is at least", 0.05, 0.95,
                              round(bundle.threshold, 2), 0.01, key="thr_value")
        sb.caption("Lower = catch more defaults, more false alarms. Applies to Predict and Model performance.")
    else:
        threshold = bundle.threshold
        sb.caption(f"Using the trained threshold {threshold:.4f} (F1-optimal in 5-fold CV on the training split).")
    with sb.expander("Deployment self-check"):
        for c in checks:
            st.markdown(f"{'✅' if c.ok else '⚠️'} **{c.label}**: {c.detail}")
    sb.divider()
    sb.caption("Demo project on Lending Club data. Not for real credit decisions.")
    return threshold


# --------------------------------------------------------------------------- tab 1: explore
EXPLORE_ROWS = [
    [("donut", "Outcome split", "Share of the loans in view that defaulted"),
     ("grade_line", "Default rate by grade", "A = safest, G = riskiest. Dashed line is the overall rate"),
     ("term_bar", "Default rate by term", "Short against long loans")],
    [("purpose_bar", "Default rate by purpose", "Share of loans that defaulted in each purpose"),
     ("heat", "Default rate by grade and term", "Darker means higher. Cells under 30 loans are hidden"),
     ("area", "Loans by amount", "Stacked area of loans per amount band, by outcome")],
    [("dti_line", "Default rate by DTI", "Debt-to-income band. Dashed line is the overall rate"),
     ("emp_line", "Default rate by employment length", "Years in the current job. Dashed line is the overall rate"),
     ("bubble", "Default rate by income band", "Bubble size is the number of loans")],
    [("rate_bar", "Default rate by interest rate", "Each bar is an interest-rate band"),
     ("util_line", "Default rate by revolving utilisation", "Share of the revolving credit line in use"),
     ("scatter", "Interest rate vs. DTI", "Each dot is a loan (up to 1,500 shown)")],
    [("treemap", "Loans by home ownership and verification", "Tile size is loans, colour is default rate")],
]


def render_explore(df: pd.DataFrame) -> None:
    for col, (big, txt) in zip(st.columns(4), tables.key_findings(df)):
        col.markdown(f'<div class="finding"><div class="big">{big}</div><div class="txt">{txt}</div></div>', unsafe_allow_html=True)
    st.write("")
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        purpose = c1.selectbox("Loan purpose", ["All"] + sorted(df["purpose"].unique()), key="f_purpose",
                               format_func=lambda p: "All purposes" if p == "All" else pretty(p))
        term = c2.selectbox("Term", ["All"] + [int(t) for t in sorted(df["term_months"].unique())], key="f_term",
                            format_func=lambda t: "All terms" if t == "All" else f"{t} months")
        home = c3.selectbox("Home ownership", ["All"] + sorted(df["home_ownership"].unique()), key="f_home",
                            format_func=lambda h: h if h == "All" else h.title())
        lo, hi = int(np.floor(df["int_rate_pct"].min())), int(np.ceil(df["int_rate_pct"].max()))
        min_rate = c4.slider("Minimum interest rate (%)", lo, hi, lo, key="f_rate")

    view = explore_cached(purpose, term, home, min_rate)
    if view is None:
        st.warning("No loans match these filters. Loosen a filter to see charts.")
        return
    k = view["kpis"]
    for col, (label, key) in zip(st.columns(5), [("Loans", "loans"), ("Default rate", "default_rate"), ("Defaulted", "defaulted"),
                                                  ("Average loan", "avg_loan"), ("Average interest rate", "avg_rate")]):
        col.metric(label, k[key])
    for row in EXPLORE_ROWS:
        for col, (key, title, sub) in zip(st.columns(len(row)), row):
            with col, st.container(border=True):
                panel(title, sub, view["figures"][key], key=f"ex_{key}")
    st.caption("Rates for groups under 30 loans are noisy. Filters apply to every chart and number above.")


# --------------------------------------------------------------------------- tab 2: predict
def render_single(bundle: core.ModelBundle, ranges: dict, threshold: float, base_rate: float) -> None:
    d = bundle.defaults
    form, result = st.columns([3, 2], gap="large")
    with form:
        st.markdown("##### Loan")
        a, b, c = st.columns(3)
        loan_amnt = int_field(a, "Loan amount ($)", "loan_amnt", ranges, d, step=500)
        terms = [36, 60]
        term = b.selectbox("Term", terms, index=terms.index(int(d["term_months"])) if int(d["term_months"]) in terms else 0,
                           format_func=lambda t: f"{t} months", key="in_term")
        int_rate = float_field(c, "Interest rate (%)", "int_rate_pct", ranges, d)
        a, b = st.columns(2)
        sub_grade = a.selectbox("Sub-grade", core.SUB_GRADES, index=min(max(int(d["sub_grade"]) - 1, 0), 34), key="in_sub_grade")
        purposes = bundle.categories["purpose"]
        purpose = b.selectbox("Purpose", purposes, index=purposes.index(d["purpose"]) if d["purpose"] in purposes else 0,
                              format_func=pretty, key="in_purpose")

        st.markdown("##### Borrower")
        a, b, c = st.columns(3)
        annual_inc = int_field(a, "Annual income ($)", "annual_inc", ranges, d, step=1000)
        emp_opts = [-1] + list(range(11))
        emp = b.selectbox("Employment length", emp_opts, index=emp_opts.index(int(d["emp_length"])) if d["emp_length"] == d["emp_length"] else 0,
                          key="in_emp", format_func=lambda v: "Not provided" if v == -1 else "Less than 1 year" if v == 0
                          else "10+ years" if v == 10 else f"{v} year{'s' if v > 1 else ''}")
        dti = float_field(c, "Debt-to-income (DTI)", "dti", ranges, d)
        a, b = st.columns(2)
        homes = bundle.categories["home_ownership"]
        home = a.selectbox("Home ownership", homes, index=homes.index(d["home_ownership"]) if d["home_ownership"] in homes else 0,
                           format_func=str.title, key="in_home")
        vers = bundle.categories["verification_status"]
        verification = b.selectbox("Income verification", vers, index=vers.index(d["verification_status"]) if d["verification_status"] in vers else 0,
                                   key="in_verif")

        st.markdown("##### Credit file")
        a, b, c = st.columns(3)
        history = int_field(a, "Credit history (years)", "credit_history_years", ranges, d)
        open_acc = int_field(b, "Open accounts", "open_acc", ranges, d)
        total_acc = int_field(c, "Total accounts", "total_acc", ranges, d)
        a, b, c = st.columns(3)
        revol_bal = int_field(a, "Revolving balance ($)", "revol_bal", ranges, d, step=500)
        revol_util = float_field(b, "Revolving utilisation (%)", "revol_util_pct", ranges, d)
        inquiries = int_field(c, "Inquiries, last 6 months", "inq_last_6mths", ranges, d)
        a, b = st.columns(2)
        delinq_2y = int_field(a, "Delinquencies, last 2 years", "delinq_2yrs", ranges, d)
        bankruptcies = int_field(b, "Public-record bankruptcies", "pub_rec_bankruptcies", ranges, d)

        st.markdown("##### Negative records")
        a, b = st.columns(2)
        has_delinq = a.checkbox("Delinquency on file", value=False, key="in_has_delinq")
        m_delinq = int_field(a, "Months since last delinquency", "mths_since_last_delinq", ranges, d, disabled=not has_delinq)
        has_record = b.checkbox("Public record on file", value=False, key="in_has_record")
        m_record = int_field(b, "Months since last public record", "mths_since_last_record", ranges, d, disabled=not has_record)
        st.caption("Unticked means no such event on file, which is how the model was trained "
                   "(blank months are filled with 120). Inputs are limited to the range seen in the training data.")

    values = {
        "loan_amnt": loan_amnt, "term_months": term, "int_rate_pct": int_rate, "sub_grade": sub_grade,
        "emp_length": np.nan if emp == -1 else emp, "home_ownership": home, "annual_inc": annual_inc,
        "verification_status": verification, "purpose": purpose, "dti": dti, "delinq_2yrs": delinq_2y,
        "inq_last_6mths": inquiries, "mths_since_last_delinq": m_delinq if has_delinq else np.nan,
        "mths_since_last_record": m_record if has_record else np.nan, "open_acc": open_acc, "revol_bal": revol_bal,
        "revol_util_pct": revol_util, "total_acc": total_acc, "pub_rec_bankruptcies": bankruptcies,
        "has_delinq": float(has_delinq), "has_record": float(has_record), "credit_history_years": history,
    }
    with result:
        st.markdown("##### Result")
        if open_acc > total_acc:
            st.error("Open accounts cannot be greater than total accounts. Fix the credit-file inputs to see a prediction.")
            return
        frame = core.applicant_frame(values, bundle)
        proba = float(core.predict(bundle, frame, threshold)["default_probability"].iloc[0])
        st.plotly_chart(charts.gauge(proba, threshold), key="gauge", theme=None, config=PLOT_CONFIG)
        st.metric("Estimated default probability", f"{proba:.1%}",
                  delta=f"{(proba - base_rate) * 100:+.1f} pts vs. portfolio average ({base_rate:.1%})", delta_color="inverse")
        if proba >= threshold:
            st.error(f"Flagged as likely default (probability is at or above the {threshold:.3f} threshold).")
        else:
            st.success(f"Not flagged (probability is below the {threshold:.3f} threshold).")
        if delinq_2y > 0 and not has_delinq:
            st.warning("Every borrower with recent delinquencies had a delinquency on file in the training data. "
                       "Consider ticking 'Delinquency on file'.")
        with st.expander("Exact row sent to the model"):
            st.dataframe(pd.DataFrame({"feature": frame.columns, "value": [str(v) for v in frame.iloc[0]]}), hide_index=True)


def render_batch(bundle: core.ModelBundle, df: pd.DataFrame, ev: core.Evaluation, ranges: dict, threshold: float) -> None:
    with st.expander("File format", expanded=False):
        required = [c for c in bundle.columns if c not in core.OPTIONAL_INPUTS]
        st.markdown(
            "One row per applicant, **CSV with a header row**. Required columns: `" + "`, `".join(required) + "`.\n\n"
            "Optional: `mths_since_last_delinq`, `mths_since_last_record` (blank = none on file); `has_delinq` and `has_record` "
            "are derived from them when absent. `sub_grade` can be letters (`B3`) or 1-35. Extra columns are kept and ignored. "
            f"Up to {core.MAX_BATCH_ROWS:,} rows.")
        template = core.template_frame(df, ev, bundle)
        st.download_button("Download sample file (5 held-out loans)", template.to_csv(index=False).encode("utf-8"),
                           file_name="loan_batch_template.csv", mime="text/csv", key="dl_template")

    upload = st.file_uploader("Upload a CSV to score", type=["csv"], key="batch_file")
    if upload is None:
        st.info("Upload a CSV to score many applicants at once.")
        return
    try:
        raw = pd.read_csv(upload)
    except pd.errors.EmptyDataError:
        st.error("That file is empty.")
        return
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        st.error(f"Could not read the file as CSV: {exc}")
        return

    check = core.validate_batch(raw, bundle, ranges)
    if check.errors:
        for msg in check.errors:
            st.error(msg)
        return
    res = core.predict(bundle, check.frame, threshold)
    out = raw.copy()
    out["default_probability"] = res["default_probability"].round(4)
    out["predicted_default"] = res["predicted_default"]
    out["data_issues"] = check.row_issues
    flagged_rows = int((check.row_issues != "").sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Applicants scored", f"{len(out):,}")
    m2.metric("Flagged as default", f"{int(res['predicted_default'].sum()):,}", f"{res['predicted_default'].mean():.1%} of file", delta_color="off")
    m3.metric("Mean probability", f"{res['default_probability'].mean():.1%}")
    m4.metric("Rows with data issues", f"{flagged_rows:,}")
    if check.warnings:
        with st.expander(f"Data checks ({len(check.warnings)})", expanded=flagged_rows > 0):
            st.caption("Rows are still scored; the pipeline imputes blanks and ignores unknown categories. "
                       "See the data_issues column in the download.")
            for w in check.warnings:
                st.markdown(f"- {w}")

    st.plotly_chart(charts.batch_histogram(res["default_probability"].to_numpy(), threshold), key="batch_hist", theme=None, config=PLOT_CONFIG)
    st.markdown("**Highest-risk applicants** (top 200)")
    st.dataframe(out.sort_values("default_probability", ascending=False).head(200), hide_index=True,
                 column_config={"default_probability": st.column_config.ProgressColumn("default_probability", min_value=0.0, max_value=1.0, format="%.3f")})
    st.download_button("Download all predictions (CSV)", out.to_csv(index=False).encode("utf-8"),
                       file_name="loan_default_predictions.csv", mime="text/csv", type="primary", key="dl_predictions")
    st.caption("Rows that were part of the model's training data will score better than new applicants would.")


def render_predict(bundle, df, ev, ranges, threshold) -> None:
    single, batch = st.tabs(["Single applicant", "Batch CSV"])
    with single:
        render_single(bundle, ranges, threshold, float(df[core.TARGET].mean()))
    with batch:
        render_batch(bundle, df, ev, ranges, threshold)


# --------------------------------------------------------------------------- tab 3: model performance
def render_performance(ev: core.Evaluation, threshold: float) -> None:
    m = core.metrics_at(ev, threshold)
    st.caption(f"HistGradientBoosting scored on {len(ev.y_test):,} held-out loans (20% stratified split, random_state=42). "
               f"Threshold {threshold:.3f}; ROC-AUC {ev.auc:.3f}.")
    for col, (label, key) in zip(st.columns(4), [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")]):
        col.metric(label, f"{m[key]:.1%}")
    figs = charts.model_figures(ev, threshold, m["confusion"])
    for col, (key, title, sub) in zip(st.columns(3), [
            ("cm", "Confusion matrix", "Actual (rows) against predicted (columns)"),
            ("roc", "ROC curve", f"ROC-AUC {ev.auc:.3f} (0.5 = random). Dot is the chosen threshold"),
            ("imp", "What the model relies on", "Top 10 features by permutation importance (AUC drop)")]):
        with col, st.container(border=True):
            panel(title, sub, figs[key], key=f"perf_{key}")
    left, right = st.columns(2)
    with left, st.container(border=True):
        panel("Predicted probabilities", "Test loans per probability bin, by actual outcome. The dashed line is the threshold", figs["prob"], key="perf_prob")
    with right, st.container(border=True):
        st.markdown("**Model comparison**")
        st.caption("Results from the modelling notebook on the same test split")
        st.dataframe(tables.MODEL_COMPARISON, hide_index=True)


# --------------------------------------------------------------------------- tab 4: data preparation
def render_prep(df: pd.DataFrame, ev: core.Evaluation) -> None:
    with st.container(border=True):
        st.markdown("**Cleaning decisions**")
        st.caption("Every check, what it found and what was done")
        st.dataframe(tables.cleaning_decisions(df[core.source_columns(df)], len(ev.y_test)), hide_index=True)
    with st.container(border=True):
        st.markdown("**Features and encodings**")
        st.caption("No feature uses loan_status. Dropped installment, pub_rec and addr_state.")
        st.dataframe(tables.FEATURES, hide_index=True)


# --------------------------------------------------------------------------- main
def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    try:
        bundle = get_bundle()
        df = get_data()
        ev = get_evaluation()
        ranges = get_ranges()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:  # noqa: BLE001 - show a readable deploy hint instead of a stack trace
        st.error("The model or data could not be loaded.")
        st.code(f"{type(exc).__name__}: {exc}")
        st.info("Most common cause: the scikit-learn version differs from the one used to save loan_model.joblib "
                "(1.9.1). Pin scikit-learn==1.9.1 in requirements.txt and use Python 3.11-3.13.")
        st.stop()

    checks = core.check_alignment(bundle, df)
    threshold = render_sidebar(bundle, checks)

    st.markdown(f'<div class="hero"><div class="eyebrow">ANALYTICS LAB  /  CLASSIFICATION</div><div class="title">Loan default</div>'
                f'<div class="sub">{len(df):,} loans. {df[core.TARGET].mean():.1%} defaulted.</div></div>', unsafe_allow_html=True)
    if bundle.version_warnings:
        st.warning("scikit-learn version mismatch: " + bundle.version_warnings[0] + " Predictions may be unreliable; "
                   "pin scikit-learn==1.9.1.")

    t_explore, t_predict, t_perf, t_prep = st.tabs(["Explore", "Predict default", "Model performance", "Data preparation"])
    with t_explore:
        render_explore(df)
    with t_predict:
        render_predict(bundle, df, ev, ranges, threshold)
    with t_perf:
        render_performance(ev, threshold)
    with t_prep:
        render_prep(df, ev)
    st.caption("Lending Club loan data. Cleaned in loan_EDA_final.ipynb; model from Loan_HistGB_BM.ipynb.")


main()
