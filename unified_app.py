from pathlib import Path

import pandas as pd
import streamlit as st

# لازم يكون أول أمر streamlit في الملف
st.set_page_config(page_title="Unified System", layout="wide")

import churn_page  # noqa: E402
import loan_page  # noqa: E402

BASE = Path(__file__).parent


@st.cache_data(show_spinner=False)
def load_loan_kpis():
    d = pd.read_csv(BASE / "loan_clean.csv")
    return {"loans": len(d), "default_rate": d["loan_status"].mean(),
            "avg_amount": d["loan_amnt"].mean(), "avg_rate": d["int_rate_pct"].mean()}


st.sidebar.title("Main Menu")
page = st.sidebar.radio("Select System:", ["Loan System", "Churn System"], key="system")

# الـ KPI في الـ sidebar بتظهر في اللون بس
if page == "Loan System":
    k = load_loan_kpis()
    st.sidebar.subheader("Loan KPI")
    c1, c2 = st.sidebar.columns(2)
    c1.metric("Loans", f"{k['loans']:,}")
    c2.metric("Default rate", f"{k['default_rate']:.1%}")
    c3, c4 = st.sidebar.columns(2)
    c3.metric("Avg loan", f"${k['avg_amount']:,.0f}")
    c4.metric("Avg rate", f"{k['avg_rate']:.1f}%")

if page == "Loan System":
    loan_page.show()
else:
    churn_page.show()
