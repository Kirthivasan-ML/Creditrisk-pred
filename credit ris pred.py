# run_credit_shap_cpu_safe.py
# Safe CPU-only pipeline for credit + SHAP.
# IMPORTANT: set CUDA_VISIBLE_DEVICES before any heavy imports to avoid GPU native lib load errors.

import os
# Force CPU-only to avoid CUDA native lib load issues in environments with broken GPU libs
os.environ["CUDA_VISIBLE_DEVICES"] = ""
# Some environments respond to this too; harmless if unset:
os.environ["FORCE_CPU"] = "1"

import warnings
warnings.filterwarnings("ignore")

# Standard imports (safe after forcing CPU)
import json
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import joblib

# Try to import xgboost but force CPU usage
USE_XGBOOST = True
try:
    from xgboost import XGBClassifier
    # Ensure XGBoost uses CPU only via tree_method if needed
    XGB_CPU_PARAMS = {"tree_method": "hist", "n_jobs": -1}
except Exception:
    USE_XGBOOST = False
    XGB_CPU_PARAMS = {}

# Import SHAP after CPU env var set
try:
    import shap
except Exception as e:
    raise RuntimeError("shap import failed. Install shap (pip install shap). Full error: " + str(e))

BASE_DIR = "credit_shap_outputs_cpu"
os.makedirs(BASE_DIR, exist_ok=True)
for d in ["data", "models", "shap", "reports"]:
    os.makedirs(os.path.join(BASE_DIR, d), exist_ok=True)

# 1) Generate synthetic dataset
def generate_synthetic_credit_data(n_samples=5000, random_state=42):
    X, y = make_classification(n_samples=n_samples, n_features=10, n_informative=6,
                               n_redundant=2, weights=[0.85,0.15], flip_y=0.01,
                               class_sep=1.0, random_state=random_state)
    df = pd.DataFrame(X, columns=[f"cont_feat_{i}" for i in range(X.shape[1])])
    df["target_default"] = y
    rng = np.random.RandomState(random_state)
    df["age"] = (rng.normal(40, 12, size=n_samples)).astype(int).clip(18, 90)
    df["income"] = (np.exp(rng.normal(10.5, 0.8, size=n_samples))).clip(1000, 200000)
    df["loan_amount"] = (np.abs(rng.normal(15000, 10000, size=n_samples))).clip(500, 100000)
    df["term_months"] = rng.choice([12,24,36,48,60], size=n_samples, p=[0.05,0.1,0.4,0.3,0.15])
    df["num_open_accounts"] = rng.poisson(3, size=n_samples).clip(0,20)
    df["num_derogatory_marks"] = rng.poisson(0.2, size=n_samples).clip(0,10)
    df["credit_score"] = (rng.normal(680,60,size=n_samples)).clip(300,850).astype(int)
    df["home_ownership"] = rng.choice(["RENT","MORTGAGE","OWN","OTHER"], size=n_samples, p=[0.45,0.35,0.15,0.05])
    df["purpose"] = rng.choice(["debt_consolidation","credit_card","home_improvement","major_purchase","small_business","other"], size=n_samples)
    df["employment_length_years"] = rng.choice(list(range(0,31))+[40], size=n_samples)
    for col in ["income","credit_score","num_derogatory_marks"]:
        mask = rng.uniform(size=n_samples) < 0.02
        df.loc[mask, col] = np.nan
    df["loan_income_ratio"] = df["loan_amount"] / (df["income"] + 1)
    cols = [c for c in df.columns if c != "target_default"]
    df = df[cols + ["target_default"]]
    return df

df = generate_synthetic_credit_data(5000)
fn_data = os.path.join(BASE_DIR, "data", "credit_synthetic.csv")
df.to_csv(fn_data, index=False)
print("Saved dataset:", fn_data)

# 2) Preprocess and split
target = "target_default"
features = [c for c in df.columns if c != target]
numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_features = [c for c in numeric_features if c != target]
categorical_features = [c for c in df.columns if c not in numeric_features + [target]]

numeric_transformer = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
categorical_transformer = Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse=False))])
preprocessor = ColumnTransformer([("num", numeric_transformer, numeric_features), ("cat", categorical_transformer, categorical_features)], remainder="drop")

X = df[features]; y = df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
preprocessor.fit(X_train)
ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
ohe_cols = preprocessor.transformers_[1][2]
transformed_feature_names = numeric_features + list(ohe.get_feature_names_out(ohe_cols))

# 3) Train models (force CPU)
if USE_XGBOOST:
    clf_complex = XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42, **XGB_CPU_PARAMS)
else:
    clf_complex = RandomForestClassifier(random_state=42, n_jobs=-1)

complex_pipeline = Pipeline([("preprocessor", preprocessor), ("clf", clf_complex)])
param_dist = {"clf__n_estimators":[100,200], "clf__max_depth":[3,5,8]} if USE_XGBOOST else {"clf__n_estimators":[100,200], "clf__max_depth":[5,10,None]}
rs_complex = RandomizedSearchCV(complex_pipeline, param_distributions=param_dist, n_iter=6, cv=3, scoring="roc_auc", random_state=42, n_jobs=-1)
rs_complex.fit(X_train, y_train)
best_complex = rs_complex.best_estimator_

logreg = LogisticRegression(max_iter=2000, solver="saga", random_state=42)
log_pipeline = Pipeline([("preprocessor", preprocessor), ("clf", logreg)])
rs_log = RandomizedSearchCV(log_pipeline, param_distributions={"clf__C":[0.01,0.1,1,5]}, n_iter=4, cv=3, scoring="roc_auc", random_state=42, n_jobs=-1)
rs_log.fit(X_train, y_train)
best_log = rs_log.best_estimator_

joblib.dump(best_complex, os.path.join(BASE_DIR, "models", "complex_model.pkl"))
joblib.dump(best_log, os.path.join(BASE_DIR, "models", "logreg_model.pkl"))
print("Saved models.")

# 4) Predict & evaluate
y_pred_complex_proba = best_complex.predict_proba(X_test)[:,1]
y_pred_log_proba = best_log.predict_proba(X_test)[:,1]
auc_complex = roc_auc_score(y_test, y_pred_complex_proba)
auc_log = roc_auc_score(y_test, y_pred_log_proba)
print(f"ROC-AUC complex: {auc_complex:.4f}, logistic: {auc_log:.4f}")

# 5) SHAP analysis - TreeExplainer or Kernel if necessary
X_train_t = best_complex.named_steps["preprocessor"].transform(X_train)
X_test_t = best_complex.named_steps["preprocessor"].transform(X_test)

if isinstance(best_complex.named_steps["clf"], (RandomForestClassifier,)):
    explainer_complex = shap.TreeExplainer(best_complex.named_steps["clf"])
    shap_values_complex = explainer_complex.shap_values(X_test_t)
    shap_vals_complex_class1 = shap_values_complex[1] if isinstance(shap_values_complex, list) else shap_values_complex
else:
    try:
        explainer_complex = shap.TreeExplainer(best_complex.named_steps["clf"])
        shap_values_complex = explainer_complex.shap_values(X_test_t)
        shap_vals_complex_class1 = shap_values_complex[1] if isinstance(shap_values_complex, list) else shap_values_complex
    except Exception:
        background = shap.sample(X_train_t, 200, random_state=42)
        explainer_complex = shap.KernelExplainer(lambda z: best_complex.named_steps["clf"].predict_proba(z)[:,1], background)
        shap_vals_complex_class1 = explainer_complex.shap_values(X_test_t, nsamples=100)

explainer_log = shap.LinearExplainer(best_log.named_steps["clf"], best_log.named_steps["preprocessor"].transform(X_train), feature_perturbation="interventional")
X_test_t_log = best_log.named_steps["preprocessor"].transform(X_test)
shap_vals_logreg_class1 = explainer_log.shap_values(X_test_t_log)

# 6) Global importance and save PNGs
shap_df_complex = pd.DataFrame(shap_vals_complex_class1, columns=transformed_feature_names)
shap_df_log = pd.DataFrame(shap_vals_logreg_class1, columns=transformed_feature_names)
global_imp_complex = shap_df_complex.abs().mean().sort_values(ascending=False)
global_imp_log = shap_df_log.abs().mean().sort_values(ascending=False)

plt.figure(figsize=(8,6))
global_imp_complex.head(15).sort_values().plot(kind="barh")
plt.title("Complex model mean(|SHAP|) - top 15")
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "shap", "xgb_summary.png"), dpi=150)
plt.close()

plt.figure(figsize=(8,6))
global_imp_log.head(15).sort_values().plot(kind="barh")
plt.title("Logistic regression mean(|SHAP|) - top 15")
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "shap", "logreg_summary.png"), dpi=150)
plt.close()

print("Saved SHAP summary PNGs in:", os.path.join(BASE_DIR, "shap"))

# 7) Per-case picks and save interactive force plots as HTML (or fallback PNG)
test_df = X_test.reset_index(drop=True).copy()
test_df["y_true"] = y_test.reset_index(drop=True)
test_df["prob_complex"] = y_pred_complex_proba
test_df["prob_logreg"] = y_pred_log_proba

idx_high = test_df["prob_complex"].idxmax()
idx_low = test_df["prob_complex"].idxmin()
idx_border = (test_df["prob_complex"] - 0.5).abs().idxmin()
case_indices = {"high_risk": idx_high, "low_risk": idx_low, "borderline": idx_border}

for case_name, idx in case_indices.items():
    x_instance = X_test_t[idx:idx+1]
    try:
        expected_v = explainer_complex.expected_value[1] if isinstance(explainer_complex.expected_value, (list, tuple, np.ndarray)) else explainer_complex.expected_value
    except Exception:
        expected_v = None
    sv = shap_vals_complex_class1[idx]
    try:
        fp = shap.force_plot(expected_v, sv, x_instance, feature_names=transformed_feature_names, matplotlib=False)
        shap.save_html(os.path.join(BASE_DIR, "shap", f"force_{case_name}_complex.html"), fp)
    except Exception:
        top = pd.Series(sv, index=transformed_feature_names).abs().sort_values(ascending=False).head(8)
        plt.figure(); top.sort_values().plot(kind="barh"); plt.tight_layout()
        plt.savefig(os.path.join(BASE_DIR, "shap", f"force_{case_name}_complex.png"), dpi=150); plt.close()

    # logistic
    ev_log = explainer_log.expected_value
    sv_log = shap_vals_logreg_class1[idx]
    try:
        fp_log = shap.force_plot(ev_log, sv_log, x_instance, feature_names=transformed_feature_names, matplotlib=False)
        shap.save_html(os.path.join(BASE_DIR, "shap", f"force_{case_name}_logreg.html"), fp_log)
    except Exception:
        top = pd.Series(sv_log, index=transformed_feature_names).abs().sort_values(ascending=False).head(8)
        plt.figure(); top.sort_values().plot(kind="barh"); plt.tight_layout()
        plt.savefig(os.path.join(BASE_DIR, "shap", f"force_{case_name}_logreg.png"), dpi=150); plt.close()

print("Saved per-case SHAP artifacts.")

# 8) Save a concise interpretability report (template)
report_lines = []
report_lines.append("# Interpretability report (auto-generated - manual review required)")
report_lines.append(f"Generated: {datetime.utcnow().isoformat()} UTC")
report_lines.append("\n## Models performance")
report_lines.append(f"- Complex ROC-AUC: {auc_complex:.4f}")
report_lines.append(f"- Logistic ROC-AUC: {auc_log:.4f}")
report_lines.append("\n## Note to reviewer")
report_lines.append("Open the files in the 'shap' folder. Manually inspect the PNGs and HTML force plots and write a short critical comparison of the top 5 features for each model and a feature-by-feature explanation for each selected case.")
with open(os.path.join(BASE_DIR, "reports", "interpretability_report_template.md"), "w") as f:
    f.write("\n".join(report_lines))

# 9) Save meta for immediate copy/paste to chat (so we can write the final manual analysis)
meta = {
    "top5_complex": list(global_imp_complex.head(5).index),
    "top5_log": list(global_imp_log.head(5).index),
    "case_indices": case_indices,
    "auc_complex": float(auc_complex),
    "auc_log": float(auc_log)
}
with open(os.path.join(BASE_DIR, "reports", "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

print("Done. All files under", BASE_DIR)
print("Top 5 complex:", meta["top5_complex"])
print("Top 5 logistic:", meta["top5_log"])
print("Case indices:", meta["case_indices"])
