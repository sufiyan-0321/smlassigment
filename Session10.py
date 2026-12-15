"""
Session10.py — Complete Assignment Solutions (Questions 1 to 4)
Logistic Regression, Odds Ratios, Sigmoid Thresholds & Multi-Class Classification
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# QUESTION 1:
# Generate 400 students of a fictional coaching class in a notebook named
# 'coaching_logistic.ipynb', with study_hours (0 to 30 per week),
# attendance_pct (40 to 100) and previous_mock_score (20 to 95). Draw passed
# (1 or 0) from probability 1/(1+exp(-z)) with z = -10 + 0.15 x study_hours +
# 0.06 x attendance_pct + 0.07 x previous_mock_score, using np.random.seed(42).
# Save as 'coaching_results.csv' and print the pass rate.
# ==============================================================================
print("=" * 72)
print("QUESTION 1: Generate 400 Coaching Students -> 'coaching_results.csv'")
print("=" * 72)

np.random.seed(42)

n_students = 400
study_hours = np.round(np.random.uniform(0, 30, size=n_students), 2)
attendance_pct = np.round(np.random.uniform(40, 100, size=n_students), 2)
previous_mock_score = np.round(np.random.uniform(20, 95, size=n_students), 2)

z = -10.0 + 0.15 * study_hours + 0.06 * attendance_pct + 0.07 * previous_mock_score
prob_pass = 1.0 / (1.0 + np.exp(-z))
passed = (np.random.rand(n_students) < prob_pass).astype(int)

df = pd.DataFrame({
    "study_hours": study_hours,
    "attendance_pct": attendance_pct,
    "previous_mock_score": previous_mock_score,
    "passed": passed,
})

csv_path = os.path.join(BASE_DIR, "coaching_results.csv")
df.to_csv(csv_path, index=False)

pass_rate = float(df["passed"].mean() * 100.0)
print(f"Saved 400 rows to 'coaching_results.csv'")
print(f"Pass Rate: {pass_rate:.2f}% ({int(df['passed'].sum())} / {len(df)} passed)")


# ==============================================================================
# QUESTION 2:
# Split 75/25 with stratify=y and random_state=42, and fit LogisticRegression
# on all three features. Save 'odds_table.csv' with the intercept, each
# coefficient (log-odds) and np.exp(coefficient) (odds ratio) in separate
# columns, and print the test accuracy at the default 0.5 threshold.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 2: LogisticRegression, Odds Table -> 'odds_table.csv'")
print("=" * 72)

features = ["study_hours", "attendance_pct", "previous_mock_score"]
X = df[features]
y = df["passed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

test_preds = clf.predict(X_test)
test_acc = float(accuracy_score(y_test, test_preds))

b0 = float(clf.intercept_[0])
coefs = [float(c) for c in clf.coef_[0]]
terms = ["intercept"] + features
log_odds_vals = [b0] + coefs
odds_ratios = [float(np.exp(v)) for v in log_odds_vals]

odds_df = pd.DataFrame({
    "term": terms,
    "log_odds_coef": log_odds_vals,
    "odds_ratio": odds_ratios,
})

odds_path = os.path.join(BASE_DIR, "odds_table.csv")
odds_df.to_csv(odds_path, index=False)
print(odds_df.to_string(index=False))
print(f"\nTest Accuracy (default 0.5 threshold): {test_acc * 100:.2f}%")
print("Saved odds table to 'odds_table.csv'")


# ==============================================================================
# QUESTION 3:
# Fit a second LogisticRegression on study_hours alone and plot passed against
# study_hours with the S-curve computed by hand as 1/(1+np.exp(-(b0 + b1 x))),
# checked against predict_proba with np.allclose. Draw horizontal lines at
# thresholds 0.3, 0.5 and 0.7 and vertical lines where the curve crosses them,
# at x = (log(t/(1-t)) - b0)/b1. Save it as 'sigmoid_curve.png'.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 3: Single-Feature Sigmoid Curve -> 'sigmoid_curve.png'")
print("=" * 72)

clf_hours = LogisticRegression(max_iter=1000)
clf_hours.fit(X_train[["study_hours"]], y_train)

b0_h = float(clf_hours.intercept_[0])
b1_h = float(clf_hours.coef_[0][0])

x_grid = np.linspace(0, 30, 300)
p_manual = 1.0 / (1.0 + np.exp(-(b0_h + b1_h * x_grid)))
p_sklearn = clf_hours.predict_proba(pd.DataFrame({"study_hours": x_grid}))[:, 1]

matches = bool(np.allclose(p_manual, p_sklearn, atol=1e-6))
assert matches, "Manual sigmoid does not match predict_proba!"
print(f"b0 = {b0_h:.4f}, b1 = {b1_h:.4f} | np.allclose(manual, predict_proba): {matches}")

plt.figure(figsize=(9.5, 5.8))
plt.scatter(df["study_hours"], df["passed"], alpha=0.45, color="slategray", edgecolors="white", label="Students (0=Fail, 1=Pass)")
plt.plot(x_grid, p_manual, color="navy", linewidth=2.5, label="Sigmoid S-Curve")

thresh_colors = [(0.3, "orange"), (0.5, "crimson"), (0.7, "seagreen")]
for t, col in thresh_colors:
    x_cross = (np.log(t / (1.0 - t)) - b0_h) / b1_h
    plt.axhline(t, color=col, linestyle="--", linewidth=1.4, alpha=0.85, label=f"Threshold p={t} (x={x_cross:.2f} hrs)")
    plt.axvline(x_cross, color=col, linestyle=":", linewidth=1.4, alpha=0.85)
    plt.scatter([x_cross], [t], color=col, s=55, zorder=5)
    print(f"  Threshold t={t:.1f} -> crosses at study_hours = {x_cross:.2f}")

plt.title("Logistic Regression S-Curve: Pass Probability vs. Study Hours")
plt.xlabel("Weekly Study Hours")
plt.ylabel("Probability of Passing")
plt.ylim(-0.08, 1.08)
plt.legend(loc="center right", fontsize=8.5)
plt.grid(True, linestyle=":", alpha=0.5)
plt.tight_layout()

sigmoid_path = os.path.join(BASE_DIR, "sigmoid_curve.png")
plt.savefig(sigmoid_path, dpi=150)
plt.close()
print("Saved sigmoid chart to 'sigmoid_curve.png'")


# ==============================================================================
# QUESTION 4:
# Add a result_band column (Fail, Pass, or Distinction when passed is 1 and
# previous_mock_score is 75 or more), and train a multi-class LogisticRegression
# on the three features with the same split settings. Print its test accuracy,
# classes_, and the predict_proba rows for 3 students you invent, then save
# the model as 'band_model.joblib'.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 4: Multi-Class LogisticRegression -> 'band_model.joblib'")
print("=" * 72)

df["result_band"] = np.where(
    df["passed"] == 0,
    "Fail",
    np.where(df["previous_mock_score"] >= 75, "Distinction", "Pass"),
)

X_band = df[features]
y_band = df["result_band"]

X_tr_b, X_te_b, y_tr_b, y_te_b = train_test_split(
    X_band, y_band, test_size=0.25, stratify=y_band, random_state=42
)

band_model = LogisticRegression(max_iter=2000)
band_model.fit(X_tr_b, y_tr_b)

band_acc = float(accuracy_score(y_te_b, band_model.predict(X_te_b)))
print(f"Multi-class Test Accuracy : {band_acc * 100:.2f}%")
print(f"Model classes_            : {band_model.classes_}")

invented_students = pd.DataFrame([
    {"study_hours": 4.0, "attendance_pct": 52.0, "previous_mock_score": 32.0},
    {"study_hours": 16.0, "attendance_pct": 78.0, "previous_mock_score": 60.0},
    {"study_hours": 26.0, "attendance_pct": 94.0, "previous_mock_score": 86.0},
])

proba_rows = band_model.predict_proba(invented_students)
pred_bands = band_model.predict(invented_students)

print("\nPredict_proba for 3 invented students:")
for idx in range(len(invented_students)):
    row = invented_students.iloc[idx]
    probs_str = ", ".join(f"{cls}={p:.4f}" for cls, p in zip(band_model.classes_, proba_rows[idx]))
    print(
        f"  Student {idx + 1} (hrs={row['study_hours']}, att={row['attendance_pct']}%, "
        f"mock={row['previous_mock_score']}) -> Pred={pred_bands[idx]} | [{probs_str}]"
    )

band_model_path = os.path.join(BASE_DIR, "band_model.joblib")
joblib.dump(band_model, band_model_path)
print("\nSaved multi-class model to 'band_model.joblib'")
