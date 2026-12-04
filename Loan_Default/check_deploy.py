"""Pre-deploy check. Run:  python check_deploy.py
Needs only pandas / scikit-learn / joblib (no Streamlit). Exits non-zero on any failure."""
import sys

import numpy as np
import pandas as pd

import loan_core as core

failures = []


def check(label, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {label} {detail}")
    if not ok:
        failures.append(label)


bundle = core.load_bundle()
df = core.load_data()
check("model loads without sklearn version warning", not bundle.version_warnings,
      f"(runtime {bundle.sklearn_runtime})" + (f" {bundle.version_warnings[0]}" if bundle.version_warnings else ""))
for c in core.check_alignment(bundle, df):
    check(c.label, c.ok, f"- {c.detail}")

# 1. Hold-out numbers must match the notebook (AUC 0.961, F1 0.764 @ 0.269, CM [[4225,282],[126,662]])
ev = core.evaluate(bundle, df)
m = core.metrics_at(ev, bundle.threshold)
check("hold-out AUC matches notebook (0.961)", round(ev.auc, 3) == 0.961, f"(got {ev.auc:.4f})")
check("hold-out F1 matches notebook (0.764)", round(m["f1"], 3) == 0.764, f"(got {m['f1']:.4f})")
check("confusion matrix matches notebook", m["confusion"].tolist() == [[4225, 282], [126, 662]], f"(got {m['confusion'].tolist()})")

# 2. The app's alignment path must give the same probabilities as the notebook's own preprocessing
nb = df.drop(columns=["installment", "pub_rec", "addr_state", "loan_status"] + core.EXPLORE_DERIVED)
nb["sub_grade"] = nb["sub_grade"].map(core.SUB_GRADE_TO_NUM)
p_nb = bundle.model.predict_proba(nb[bundle.columns])[:, 1]
p_app = core.predict(bundle, core.to_model_frame(df, bundle))["default_probability"].to_numpy()
check("app preprocessing == notebook preprocessing", float(np.abs(p_nb - p_app).max()) < 1e-12, f"(max diff {np.abs(p_nb - p_app).max():.1e})")

# 3. Batch path: template round-trip, messy input, missing columns
ranges = core.training_ranges(df, bundle)
tpl = core.template_frame(df, ev, bundle)
bc = core.validate_batch(tpl, bundle, ranges)
check("template passes validation with no row issues", not bc.errors and (bc.row_issues == "").all(), str(bc.warnings))
minimal = tpl.drop(columns=["has_delinq", "has_record"])
bc2 = core.validate_batch(minimal, bundle, ranges)
same = np.allclose(core.predict(bundle, bc.frame)["default_probability"], core.predict(bundle, bc2.frame)["default_probability"])
check("has_* flags are derived correctly when columns are omitted", not bc2.errors and same)
messy = tpl.astype(object)  # real uploads are untyped text, so mixed values are possible
messy.loc[0, "purpose"] = "  DEBT_CONSOLIDATION "
messy.loc[1, "home_ownership"] = "castle"
messy.loc[2, "loan_amnt"] = "abc"
messy.loc[3, "open_acc"] = 99
messy.loc[4, "sub_grade"] = "Z9"
bc3 = core.validate_batch(messy, bundle, ranges)
check("messy file: scored, case/space cleaned, 4 bad rows flagged",
      not bc3.errors and bc3.row_issues.iloc[0] == "" and (bc3.row_issues.iloc[1:] != "").all(), str(bc3.row_issues.tolist()))
check("missing required column is a blocking error", bool(core.validate_batch(tpl.drop(columns=["dti"]), bundle, ranges).errors))
check("applicant default row scores", 0 <= float(core.predict(bundle, core.applicant_frame(bundle.defaults, bundle))["default_probability"].iloc[0]) <= 1)

print("\nALL CHECKS PASSED" if not failures else f"\n{len(failures)} CHECK(S) FAILED: {failures}")
sys.exit(1 if failures else 0)
