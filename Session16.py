"""
Session16.py — Complete Assignment Solutions (Questions 1 to 4)
UPI Fraud Detection, Confusion Matrices & Manual Metrics Verification
"""

import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# QUESTION 1:
# Generate 6,000 fictional UPI-style transactions in a notebook named
# 'upi_fraud_metrics.ipynb', with txn_id, amount_inr, hour, is_new_payee,
# device_changed, txns_last_hour, city_mismatch and is_fraud. Make fraud more
# likely for new payees, device changes, city mismatches, night hours and
# large amounts, so fraud is 4% to 8% overall. Use np.random.seed(42) and
# save as 'upi_fraud.csv'.
# ==============================================================================
print("=" * 72)
print("QUESTION 1: Generate 6,000 UPI Transactions -> 'upi_fraud.csv'")
print("=" * 72)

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

z_signal = (
    1.6 * is_new_payee
    + 2.1 * device_changed
    + 1.8 * city_mismatch
    + 1.1 * is_night
    + 1.4 * large_amount
    + 0.25 * txns_last_hour
)

# Shift intercept so mean fraud probability p.mean() is near 0.06
intercept = -5.50
z = intercept + z_signal
p = 1.0 / (1.0 + np.exp(-z))
is_fraud = (np.random.rand(n_txns) < p).astype(int)

df = pd.DataFrame({
    "txn_id": txn_id,
    "amount_inr": amount_inr,
    "hour": hour,
    "is_new_payee": is_new_payee,
    "device_changed": device_changed,
    "txns_last_hour": txns_last_hour,
    "city_mismatch": city_mismatch,
    "is_fraud": is_fraud,
})

df.to_csv(os.path.join(BASE_DIR, "upi_fraud.csv"), index=False)
fraud_rate = float(df["is_fraud"].mean() * 100.0)
assert 4.0 <= fraud_rate <= 8.0, f"Fraud rate {fraud_rate:.2f}% outside 4%-8% range"
print(f"Saved {len(df)} transactions to 'upi_fraud.csv'")
print(f"Mean p: {p.mean()*100:.2f}% | Actual fraud rate: {fraud_rate:.2f}% ({int(df['is_fraud'].sum())}/{len(df)})")


# ==============================================================================
# QUESTION 2:
# Split 75/25 with stratify=y and random_state=42. Train
# LogisticRegression(max_iter=1000) on scaled features and
# RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42).
# Save a figure 'upi_confusion.png' with both confusion matrices as heatmaps,
# with TN, FP, FN and TP written in the cells.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 2: Confusion Matrix Heatmaps -> 'upi_confusion.png'")
print("=" * 72)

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

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)

rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

cm_lr = confusion_matrix(y_test, y_pred_lr)
cm_rf = confusion_matrix(y_test, y_pred_rf)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, cm, title in [
    (axes[0], cm_lr, "LogisticRegression (Scaled)"),
    (axes[1], cm_rf, "RandomForest (n=100, depth=8)"),
]:
    tn_v, fp_v, fn_v, tp_v = cm.ravel()
    annot_labels = np.array([
        [f"TN\n{tn_v}", f"FP\n{fp_v}"],
        [f"FN\n{fn_v}", f"TP\n{tp_v}"],
    ])
    sns.heatmap(
        cm,
        annot=annot_labels,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred 0 (Legit)", "Pred 1 (Fraud)"],
        yticklabels=["Actual 0 (Legit)", "Actual 1 (Fraud)"],
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(title, fontsize=12, fontweight="bold")

plt.suptitle("UPI Fraud Confusion Matrices (Test Set)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "upi_confusion.png"), dpi=150)
plt.close()
print("Saved confusion matrix heatmaps to 'upi_confusion.png'")


# ==============================================================================
# QUESTION 3:
# Write a function manual_metrics(tn, fp, fn, tp) that returns accuracy,
# precision, recall and F1 using only Python arithmetic, and apply it to both
# models' confusion_matrix(...).ravel() values. Constraint: do not call any
# scoring function from sklearn.metrics in this task, apart from
# confusion_matrix.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 3: manual_metrics(tn, fp, fn, tp) Using Pure Python Arithmetic")
print("=" * 72)


def manual_metrics(tn, fp, fn, tp):
    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)
    total = tn + fp + fn + tp
    accuracy = (tn + tp) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return accuracy, precision, recall, f1


tn_lr, fp_lr, fn_lr, tp_lr = cm_lr.ravel()
acc_m_lr, prec_m_lr, rec_m_lr, f1_m_lr = manual_metrics(tn_lr, fp_lr, fn_lr, tp_lr)

tn_rf, fp_rf, fn_rf, tp_rf = cm_rf.ravel()
acc_m_rf, prec_m_rf, rec_m_rf, f1_m_rf = manual_metrics(tn_rf, fp_rf, fn_rf, tp_rf)

print(
    f"LogisticRegression -> TN={tn_lr}, FP={fp_lr}, FN={fn_lr}, TP={tp_lr} | "
    f"Acc={acc_m_lr:.4f}, Prec={prec_m_lr:.4f}, Rec={rec_m_lr:.4f}, F1={f1_m_lr:.4f}"
)
print(
    f"RandomForest       -> TN={tn_rf}, FP={fp_rf}, FN={fn_rf}, TP={tp_rf} | "
    f"Acc={acc_m_rf:.4f}, Prec={prec_m_rf:.4f}, Rec={rec_m_rf:.4f}, F1={f1_m_rf:.4f}"
)


# ==============================================================================
# QUESTION 4:
# Check manual_metrics against accuracy_score, precision_score, recall_score
# and f1_score for both models with np.isclose. Save a two-row table
# 'fraud_metrics.csv' with model, tn, fp, fn, tp, accuracy, precision,
# recall and f1.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 4: Verify with np.isclose & Save 'fraud_metrics.csv'")
print("=" * 72)

for name, y_pred, manual_vals in [
    ("LogisticRegression", y_pred_lr, (acc_m_lr, prec_m_lr, rec_m_lr, f1_m_lr)),
    ("RandomForest", y_pred_rf, (acc_m_rf, prec_m_rf, rec_m_rf, f1_m_rf)),
]:
    sk_vals = (
        accuracy_score(y_test, y_pred),
        precision_score(y_test, y_pred, zero_division=0),
        recall_score(y_test, y_pred, zero_division=0),
        f1_score(y_test, y_pred, zero_division=0),
    )
    all_match = bool(np.all(np.isclose(manual_vals, sk_vals, atol=1e-9)))
    assert all_match, f"Mismatch between manual and sklearn metrics for {name}!"
    print(f"np.isclose check for {name:<18}: {all_match}")

fraud_metrics_df = pd.DataFrame([
    {
        "model": "LogisticRegression",
        "tn": int(tn_lr),
        "fp": int(fp_lr),
        "fn": int(fn_lr),
        "tp": int(tp_lr),
        "accuracy": acc_m_lr,
        "precision": prec_m_lr,
        "recall": rec_m_lr,
        "f1": f1_m_lr,
    },
    {
        "model": "RandomForest",
        "tn": int(tn_rf),
        "fp": int(fp_rf),
        "fn": int(fn_rf),
        "tp": int(tp_rf),
        "accuracy": acc_m_rf,
        "precision": prec_m_rf,
        "recall": rec_m_rf,
        "f1": f1_m_rf,
    },
])

fraud_metrics_df.to_csv(os.path.join(BASE_DIR, "fraud_metrics.csv"), index=False)
print("\n" + fraud_metrics_df.to_string(index=False))
print("\nSaved table to 'fraud_metrics.csv'")
