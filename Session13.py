"""
Session13.py — Complete Assignment Solutions (Questions 1 to 4)
Support Vector Machines (Scaling, Kernels, DecisionBoundaryDisplay & Manual Grid)
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# QUESTION 1:
# Load load_breast_cancer() in a notebook named 'svm_kernels.ipynb', split
# 75/25 with stratify=y and random_state=42, and train SVC(kernel='linear')
# once on the raw features and once after StandardScaler fitted on the
# training rows. Save both test accuracies and training times in
# 'svm_scaling.csv'.
# ==============================================================================
print("=" * 72)
print("QUESTION 1: SVC(kernel='linear') Raw vs StandardScaler -> 'svm_scaling.csv'")
print("=" * 72)

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

# Raw linear SVC
t0 = time.perf_counter()
svc_raw = SVC(kernel="linear")
svc_raw.fit(X_train, y_train)
raw_time = time.perf_counter() - t0
raw_test_acc = float(accuracy_score(y_test, svc_raw.predict(X_test)))

# Scaled linear SVC
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

t0 = time.perf_counter()
svc_scaled = SVC(kernel="linear")
svc_scaled.fit(X_train_scaled, y_train)
scaled_time = time.perf_counter() - t0
scaled_test_acc = float(accuracy_score(y_test, svc_scaled.predict(X_test_scaled)))

scaling_df = pd.DataFrame([
    {"features": "Raw (unscaled)", "test_accuracy": raw_test_acc, "train_time_sec": raw_time},
    {"features": "StandardScaler", "test_accuracy": scaled_test_acc, "train_time_sec": scaled_time},
])
scaling_df.to_csv(os.path.join(BASE_DIR, "svm_scaling.csv"), index=False)
print(scaling_df.to_string(index=False))
print("\nSaved scaling comparison to 'svm_scaling.csv'")


# ==============================================================================
# QUESTION 2:
# Train SVC with kernel 'linear', 'rbf' and 'poly' (degree=3) on the scaled
# data from the same split. Save 'kernel_compare.csv' with train accuracy,
# test accuracy, number of support vectors (n_support_) and training time for
# each kernel.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 2: Kernel Comparison (linear, rbf, poly) -> 'kernel_compare.csv'")
print("=" * 72)

kernel_configs = [
    ("linear", SVC(kernel="linear")),
    ("rbf", SVC(kernel="rbf")),
    ("poly (degree=3)", SVC(kernel="poly", degree=3)),
]

kernel_rows = []
for k_name, clf in kernel_configs:
    t0 = time.perf_counter()
    clf.fit(X_train_scaled, y_train)
    train_time = time.perf_counter() - t0

    tr_acc = float(accuracy_score(y_train, clf.predict(X_train_scaled)))
    te_acc = float(accuracy_score(y_test, clf.predict(X_test_scaled)))
    total_sv = int(np.sum(clf.n_support_))

    kernel_rows.append({
        "kernel": k_name,
        "train_accuracy": tr_acc,
        "test_accuracy": te_acc,
        "n_support_total": total_sv,
        "n_support_per_class": str(clf.n_support_.tolist()),
        "train_time_sec": train_time,
    })

kernel_df = pd.DataFrame(kernel_rows)
kernel_df.to_csv(os.path.join(BASE_DIR, "kernel_compare.csv"), index=False)
print(kernel_df.to_string(index=False))
print("\nSaved kernel comparison to 'kernel_compare.csv'")


# ==============================================================================
# QUESTION 3:
# Keep only 'mean radius' and 'mean texture', scale them, and fit the three
# kernels. Use DecisionBoundaryDisplay.from_estimator to draw the three
# decision regions side by side with the test points on top, and save the
# figure as 'kernel_boundaries.png'.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 3: 2D Decision Boundaries -> 'kernel_boundaries.png'")
print("=" * 72)

two_cols = ["mean radius", "mean texture"]
scaler_2d = StandardScaler()
X_train_2d = scaler_2d.fit_transform(X_train[two_cols])
X_test_2d = scaler_2d.transform(X_test[two_cols])

models_2d = [
    ("Linear Kernel", SVC(kernel="linear").fit(X_train_2d, y_train)),
    ("RBF Kernel", SVC(kernel="rbf").fit(X_train_2d, y_train)),
    ("Poly Kernel (degree=3)", SVC(kernel="poly", degree=3).fit(X_train_2d, y_train)),
]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
for ax, (title, clf_2d) in zip(axes, models_2d):
    DecisionBoundaryDisplay.from_estimator(
        clf_2d,
        X_train_2d,
        response_method="predict",
        cmap=plt.cm.coolwarm,
        alpha=0.45,
        ax=ax,
    )
    scatter = ax.scatter(
        X_test_2d[:, 0],
        X_test_2d[:, 1],
        c=y_test,
        cmap=plt.cm.coolwarm,
        edgecolors="black",
        s=35,
    )
    acc_2d = accuracy_score(y_test, clf_2d.predict(X_test_2d))
    ax.set_title(f"{title} (Test Acc: {acc_2d * 100:.1f}%)")
    ax.set_xlabel("mean radius (scaled)")
    ax.set_ylabel("mean texture (scaled)")

plt.suptitle("SVM Decision Boundaries on Scaled Breast Cancer Features", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "kernel_boundaries.png"), dpi=150)
plt.close()
print("Saved 3-panel boundary plot to 'kernel_boundaries.png'")


# ==============================================================================
# QUESTION 4:
# Split 20% of the training rows off as validation. Loop C over 0.1, 1 and 10
# and gamma over 'scale', 0.01 and 0.1 for the 'rbf' kernel, and save the
# validation accuracy of all 9 pairs in 'svm_grid.csv'. Refit the best pair on
# the full training set, and report test accuracy once. Constraint: do not use
# GridSearchCV.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 4: Manual RBF Grid (9 Pairs, No GridSearchCV) -> 'svm_grid.csv'")
print("=" * 72)

X_tr_sub, X_val_sub, y_tr_sub, y_val_sub = train_test_split(
    X_train, y_train, test_size=0.20, stratify=y_train, random_state=42
)

sub_scaler = StandardScaler()
X_tr_sub_s = sub_scaler.fit_transform(X_tr_sub)
X_val_sub_s = sub_scaler.transform(X_val_sub)

grid_rows = []
for c_val in [0.1, 1, 10]:
    for g_val in ["scale", 0.01, 0.1]:
        clf = SVC(kernel="rbf", C=c_val, gamma=g_val)
        clf.fit(X_tr_sub_s, y_tr_sub)
        v_acc = float(accuracy_score(y_val_sub, clf.predict(X_val_sub_s)))
        grid_rows.append({
            "C": c_val,
            "gamma": str(g_val),
            "val_accuracy": v_acc,
        })

grid_df = pd.DataFrame(grid_rows)
grid_df.to_csv(os.path.join(BASE_DIR, "svm_grid.csv"), index=False)
print(grid_df.to_string(index=False))

best_row = grid_df.loc[grid_df["val_accuracy"].idxmax()]
best_c = float(best_row["C"])
best_gamma_raw = best_row["gamma"]
best_gamma = "scale" if best_gamma_raw == "scale" else float(best_gamma_raw)

best_svc = SVC(kernel="rbf", C=best_c, gamma=best_gamma)
best_svc.fit(X_train_scaled, y_train)
final_test_acc = float(accuracy_score(y_test, best_svc.predict(X_test_scaled)))

print(
    f"\nBest Pair: C={best_c}, gamma={best_gamma_raw} "
    f"(Validation Accuracy={best_row['val_accuracy'] * 100:.2f}%)"
)
print(f"Refitted on full training set -> Test Accuracy (evaluated once): {final_test_acc * 100:.2f}%")
print("Saved validation grid to 'svm_grid.csv'")
