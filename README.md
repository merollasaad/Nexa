# Nexa

Two end-to-end machine learning projects on classification, plus a combined Streamlit app that presents both.

| Project | Goal | Folder |
|---|---|---|
| Bank customer churn | Predict which customers are likely to leave | `churn/` |
| Loan default | Predict which loans are likely to default | `loan/` |

**Live app:** _(https://nexa-ml.streamlit.app/)_

## Repository structure

```
Nexa/
├── churn/        Churn project: cleaning, EDA, clustering, modeling, dashboard
├── loan/         Loan project: EDA, modeling, dashboard
├── combined_dashboard/   One Dash dashboard that combines both projects (runs locally)
├── deployment/   The Streamlit app (nexa-ml_app.py is the main file)
└── README.md
```

Each project folder keeps its notebooks and data files side by side, so every notebook runs as-is without changing any file path.

## churn/

| Stage | Files |
|---|---|
| Raw data | `Churn_Modelling.csv` |
| Cleaning and preprocessing | `Churn_Cleaning_Preprocessing.ipynb` / `.html`, `churn_pipeline.py`, `decision_log.csv`, `churn_cleaned.csv`, `churn_features_readable.csv`, `churn_model_ready.csv` |
| EDA | `Churn_EDA.ipynb` / `.html` |
| Clustering | `Churn_Clustering.ipynb` / `.html`, `churn_clusters.csv`, `cluster_profiles.csv` |
| Modeling | `Churn_Modeling.ipynb`, `Churn_HistGB_Final.ipynb`, `churn_model.joblib` |
| Dashboard | `churn_dashboard.py` |
| Dependencies | `requirements.txt` |

## loan/

| Stage | Files |
|---|---|
| Raw data | `Final Loan Data.csv` |
| Cleaning and EDA | `loan_EDA_final.ipynb`, `loan_clean.csv` |
| Modeling | `Loan_Modling_try_to_improve.ipynb`, `Loan_HistGB_BM.ipynb`, `loan_model.joblib` |
| Dashboard | `dashboard_final.py`, `loan_dashboard.html` |

## combined_dashboard/

A single Dash + Plotly dashboard that combines the loan and churn projects in one interface. It runs locally:

```
cd combined_dashboard
pip install -r requirements.txt
python combined_dashboard.py
```

Then open http://127.0.0.1:8050

## deployment/

The deployed app combines both projects in one Streamlit interface (a Loan page and a Churn page). It has its own copy of the data files it needs, so it runs independently of the other folders.

To run it locally:

```
cd deployment
pip install -r requirements.txt
streamlit run nexa-ml_app.py
```
