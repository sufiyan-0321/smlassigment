"""
Session17.py — Complete Assignment Solutions (Questions 1 to 4)
ROC-AUC, Precision-Recall Curves, Dummy Baseline & Log Loss (UPI Fraud)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    log_loss,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def ensure_upi_fraud():
    """Load 'upi_fraud.csv', or generate 6,000 transactions (~5.3% fraud) if missing."""
    csv_path = os.path.join(BASE_DIR, "upi_fraud.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)

    print("[Setup] 'upi_fraud.csv' not found — generating 6,000 transactions first...")
    np.random.seed(42)
    n_txns = 6000
    txn_id = [f"UPI{i:04d}" for i in range(1, n_txns + 1)]
    amount_inr = np.round(np.random.exponential(scale=3000, size=n_txns) + 50, 2)
    hour = np.random.randint(0, 24, size=n_txns)
    is_new_payee = np.random.choice([0, 1], size=n_txns, p=[0.75, 0.25])
    device_changed = np.random.choice([0, 1], size=n_txns, p=[0.90, 0.10])
    txns_last_hour = np.random.poisson(lam=1.8, size=n_txns)
    city_mismatch = np.random.choice([0, 1], size=n_txns, p=[0.88, 0.12])

    is_night = ((hour < 6) | (hour >= 22)).astype(int)
    large_amount = (amount_inr > 8000).astype(int)
    z = (
        -5.50
        + 1.6 * is_new_payee
        + 2.1 * device_changed
        + 1.8 * city_mismatch
        + 1.1 * is_night
        + 1.4 * large_amount
        + 0.25 * txns_last_hour
    )
    p = 1.0 / (1.0 + np.exp(-z))
    is_fraud = (np.random.rand(n_txns) < p).astype(int)

    df_gen = pd.DataFrame({
        "txn_id": txn_id,
        "amount_inr": amount_inr,
        "hour": hour,
        "is_new_payee": is_new_payee,
        "device_changed": device_changed,
        "txns_last_hour": txns_last_hour,
        "city_mismatch": city_mismatch,
        "is_fraud": is_fraud,
    })
    df_gen.to_csv(csv_path, index=False)
    print(f"Saved {len(df_gen)} rows to 'upi_fraud.csv' (fraud rate: {df_gen['is_fraud'].mean()*100:.2f}%)")
    return df_gen


# ==============================================================================
# QUESTION 1:
# Load 'upi_fraud.csv', rebuild the same stratified 75/25 split
# (random_state=42), and retrain the logistic regression and the random forest
# (n_estimators=100, max_depth=8). Plot both ROC curves with the AUC in the
# legend and a diagonal reference line in 'fraud_roc.png'.
# ==============================================================================
print("=" * 72)
print("QUESTION 1: ROC Curves & AUC -> 'fraud_roc.png'")
print("=" * 72)

df = ensure_upi_fraud()
feature_cols = [
    "amount_inr",
    "hour",
    "is_new_payee",
    "device_changed",
    "txns_last_hour",
    "city_mismatch",
]
X = df[feature_cols]
y = df["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr = LogisticRegression(max_iter=1000).fit(X_train_scaled, y_train)
rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42).fit(X_train, y_train)

lr_proba = lr.predict_proba(X_test_scaled)
rf_proba = rf.predict_proba(X_test)

fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_proba[:, 1])
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_proba[:, 1])

auc_lr = float(roc_auc_score(y_test, lr_proba[:, 1]))
auc_rf = float(roc_auc_score(y_test, rf_proba[:, 1]))

plt.figure(figsize=(8.5, 5.5))
plt.plot(fpr_lr, tpr_lr, linewidth=2.2, label=f"LogisticRegression (AUC = {auc_lr:.4f})")
plt.plot(fpr_rf, tpr_rf, linewidth=2.2, label=f"RandomForest (AUC = {auc_rf:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="No-Skill Diagonal (AUC = 0.5000)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — UPI Fraud Detection")
plt.legend(loc="lower right")
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "fraud_roc.png"), dpi=150)
plt.close()

print(f"LogisticRegression ROC-AUC: {auc_lr:.4f}")
print(f"RandomForest       ROC-AUC: {auc_rf:.4f}")
print("Saved ROC chart to 'fraud_roc.png'")


# ==============================================================================
# QUESTION 2:
# Plot both models' precision-recall curves from precision_recall_curve, put
# average_precision_score in each legend entry, and draw a horizontal line at
# the fraud rate of the test set as the no-skill baseline. Save the figure as
# 'fraud_pr.png'.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 2: Precision-Recall Curves -> 'fraud_pr.png'")
print("=" * 72)

prec_lr, rec_lr, _ = precision_recall_curve(y_test, lr_proba[:, 1])
prec_rf, rec_rf, _ = precision_recall_curve(y_test, rf_proba[:, 1])

ap_lr = float(average_precision_score(y_test, lr_proba[:, 1]))
ap_rf = float(average_precision_score(y_test, rf_proba[:, 1]))
test_fraud_rate = float(y_test.mean())

plt.figure(figsize=(8.5, 5.5))
plt.plot(rec_lr, prec_lr, linewidth=2.2, label=f"LogisticRegression (AP = {ap_lr:.4f})")
plt.plot(rec_rf, prec_rf, linewidth=2.2, label=f"RandomForest (AP = {ap_rf:.4f})")
plt.axhline(
    test_fraud_rate,
    linestyle="--",
    color="crimson",
    linewidth=1.8,
    label=f"No-Skill Baseline (Fraud Rate = {test_fraud_rate:.4f})",
)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curves — UPI Fraud Detection")
plt.legend(loc="upper right")
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "fraud_pr.png"), dpi=150)
plt.close()

print(f"LogisticRegression PR-AUC (AP): {ap_lr:.4f}")
print(f"RandomForest       PR-AUC (AP): {ap_rf:.4f}")
print(f"Test Fraud Rate Baseline      : {test_fraud_rate:.4f}")
print("Saved Precision-Recall chart to 'fraud_pr.png'")


# ==============================================================================
# QUESTION 3:
# Build a baseline with DummyClassifier(strategy='prior'), which always predicts
# the majority class. Print its accuracy, recall, ROC-AUC and log_loss next to
# the two models. Constraint: use predict_proba outputs, not hard labels, for
# the ROC-AUC and log loss.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 3: DummyClassifier(strategy='prior') vs LR & RF (Using predict_proba)")
print("=" * 72)

dummy = DummyClassifier(strategy="prior").fit(X_train, y_train)
dummy_proba = dummy.predict_proba(X_test)
dummy_pred = dummy.predict(X_test)
lr_pred = lr.predict(X_test_scaled)
rf_pred = rf.predict(X_test)

eval_rows = []
for name, y_pred, y_prob in [
    ("DummyClassifier(prior)", dummy_pred, dummy_proba),
    ("LogisticRegression", lr_pred, lr_proba),
    ("RandomForest(n=100, d=8)", rf_pred, rf_proba),
]:
    eval_rows.append({
        "model": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob[:, 1])),
        "pr_auc": float(average_precision_score(y_test, y_prob[:, 1])),
        "log_loss": float(log_loss(y_test, y_prob)),
    })

eval_df = pd.DataFrame(eval_rows)
print(eval_df[["model", "accuracy", "recall", "roc_auc", "log_loss"]].to_string(index=False))


# ==============================================================================
# QUESTION 4:
# Save 'fraud_eval_summary.csv' with one row for each of the dummy baseline,
# logistic regression and random forest, and the columns accuracy, recall,
# roc_auc, pr_auc and log_loss. Add a column named best_for that names the
# metric on which each model ranks first.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 4: Full Evaluation Summary -> 'fraud_eval_summary.csv'")
print("=" * 72)

higher_better = ["accuracy", "recall", "roc_auc", "pr_auc"]
lower_better = ["log_loss"]

best_lists = [[] for _ in range(len(eval_df))]
for col in higher_better:
    max_val = eval_df[col].max()
    for idx in eval_df.index[eval_df[col] == max_val]:
        best_lists[idx].append(col)

for col in lower_better:
    min_val = eval_df[col].min()
    for idx in eval_df.index[eval_df[col] == min_val]:
        best_lists[idx].append(col)

eval_df["best_for"] = [", ".join(lst) if lst else "None" for lst in best_lists]

summary_path = os.path.join(BASE_DIR, "fraud_eval_summary.csv")
eval_df.to_csv(summary_path, index=False)
print(eval_df.to_string(index=False))
print("\nSaved summary table to 'fraud_eval_summary.csv'")
