"""
Session2.py — Complete Assignment Solutions (Questions 1 to 4)
Bias-Variance Tradeoff & Polynomial Regression (Ahmedabad Auto-Rickshaw Trips)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def compute_rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# ==============================================================================
# QUESTION 1:
# Generate 100 auto-rickshaw trips for a fictional Ahmedabad city in a notebook
# named 'core_ml_concepts.ipynb', with distance_km (1 to 25, the feature) and
# fare_inr (the label) where fare_inr = 25 + 11 x distance_km +
# 0.35 x distance_km squared + noise from N(0, 25), using np.random.seed(42).
# Split it with train_test_split into 60 train, 20 validation and 20 test rows,
# and print the three shapes.
# ==============================================================================
print("=" * 65)
print("QUESTION 1: Generate Dataset & Split (60 / 20 / 20)")
print("=" * 65)

np.random.seed(42)

n_trips = 100
distance_km = np.random.uniform(1, 25, size=n_trips)
noise = np.random.normal(0, 25, size=n_trips)
fare_inr = 25 + 11 * distance_km + 0.35 * (distance_km ** 2) + noise

df = pd.DataFrame({
    "distance_km": distance_km,
    "fare_inr": fare_inr,
})

train_df, temp_df = train_test_split(df, test_size=0.4, random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

print("Train shape     :", train_df.shape)
print("Validation shape:", val_df.shape)
print("Test shape      :", test_df.shape)


# ==============================================================================
# QUESTION 2:
# Fit polynomial models of degree 1 to 10 with np.polyfit on the training rows
# only, and save a table 'degree_rmse.csv' with columns degree, train_rmse and
# val_rmse (RMSE computed with np.sqrt(np.mean(...)) and np.polyval).
# Hint: divide distance_km by 25 before fitting to avoid a RankWarning at high
# degrees.
# ==============================================================================
print("\n" + "=" * 65)
print("QUESTION 2: Polynomial Degrees 1 to 10 & Save 'degree_rmse.csv'")
print("=" * 65)

x_train = train_df["distance_km"].to_numpy() / 25.0
y_train = train_df["fare_inr"].to_numpy()

x_val = val_df["distance_km"].to_numpy() / 25.0
y_val = val_df["fare_inr"].to_numpy()

models = {}
records = []

for degree in range(1, 11):
    coeffs = np.polyfit(x_train, y_train, degree)
    models[degree] = coeffs

    train_pred = np.polyval(coeffs, x_train)
    val_pred = np.polyval(coeffs, x_val)

    train_rmse = compute_rmse(y_train, train_pred)
    val_rmse = compute_rmse(y_val, val_pred)

    records.append({
        "degree": degree,
        "train_rmse": train_rmse,
        "val_rmse": val_rmse,
    })

degree_rmse_df = pd.DataFrame(records)
degree_rmse_path = os.path.join(BASE_DIR, "degree_rmse.csv")
degree_rmse_df.to_csv(degree_rmse_path, index=False)

print(degree_rmse_df.to_string(index=False))
print("\nSaved table to 'degree_rmse.csv'")


# ==============================================================================
# QUESTION 3:
# Plot train RMSE and validation RMSE against degree on one chart saved as
# 'bias_variance_curve.png', mark the degree with the lowest validation RMSE
# with a vertical line, and shade the underfitting region (left of it) and the
# overfitting region (right of it) with plt.axvspan.
# ==============================================================================
print("\n" + "=" * 65)
print("QUESTION 3: Plot Bias-Variance Curve -> 'bias_variance_curve.png'")
print("=" * 65)

best_row = degree_rmse_df.loc[degree_rmse_df["val_rmse"].idxmin()]
best_degree = int(best_row["degree"])
best_val_rmse = float(best_row["val_rmse"])

plt.figure(figsize=(9, 5.5))
plt.plot(
    degree_rmse_df["degree"],
    degree_rmse_df["train_rmse"],
    marker="o",
    linewidth=2,
    label="Train RMSE",
)
plt.plot(
    degree_rmse_df["degree"],
    degree_rmse_df["val_rmse"],
    marker="s",
    linewidth=2,
    label="Validation RMSE",
)

plt.axvline(
    best_degree,
    color="green",
    linestyle="--",
    linewidth=2,
    label=f"Best Degree ({best_degree}, Val RMSE={best_val_rmse:.2f})",
)

plt.axvspan(1, best_degree, color="skyblue", alpha=0.22, label="Underfitting Region")
plt.axvspan(best_degree, 10, color="salmon", alpha=0.22, label="Overfitting Region")

plt.xticks(range(1, 11))
plt.xlim(1, 10)
plt.xlabel("Polynomial Degree")
plt.ylabel("RMSE (INR)")
plt.title("Bias-Variance Tradeoff: Ahmedabad Auto-Rickshaw Fare Prediction")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()

chart_path = os.path.join(BASE_DIR, "bias_variance_curve.png")
plt.savefig(chart_path, dpi=150)
plt.close()

print(f"Best Degree (lowest validation RMSE): {best_degree} (Val RMSE = {best_val_rmse:.4f})")
print("Saved chart to 'bias_variance_curve.png'")


# ==============================================================================
# QUESTION 4:
# Refit the best degree on train and validation rows together, then evaluate
# degrees 1, the best degree and 10 on the test rows and save 'overfit_check.csv'
# with train, validation and test RMSE for each. Run Restart & Run All before
# submitting. Constraint: touch the test rows only once, in this task.
# ==============================================================================
print("\n" + "=" * 65)
print("QUESTION 4: Refit Best Degree & Final Test Evaluation (Touch Once)")
print("=" * 65)

# Combine train + validation rows for refitting the best degree
x_train_val = np.concatenate([x_train, x_val])
y_train_val = np.concatenate([y_train, y_val])
refit_best_coeffs = np.polyfit(x_train_val, y_train_val, best_degree)

# Touch test rows only here (once)
x_test = test_df["distance_km"].to_numpy() / 25.0
y_test = test_df["fare_inr"].to_numpy()

eval_degrees = []
for d in [1, best_degree, 10]:
    if d not in eval_degrees:
        eval_degrees.append(d)

overfit_rows = []
for d in eval_degrees:
    row_info = degree_rmse_df[degree_rmse_df["degree"] == d].iloc[0]
    coeffs_for_test = refit_best_coeffs if d == best_degree else models[d]
    test_pred = np.polyval(coeffs_for_test, x_test)
    test_rmse = compute_rmse(y_test, test_pred)

    overfit_rows.append({
        "degree": d,
        "train_rmse": float(row_info["train_rmse"]),
        "val_rmse": float(row_info["val_rmse"]),
        "test_rmse": test_rmse,
    })

overfit_df = pd.DataFrame(overfit_rows)
overfit_path = os.path.join(BASE_DIR, "overfit_check.csv")
overfit_df.to_csv(overfit_path, index=False)

print(overfit_df.to_string(index=False))
print("\nSaved final comparison to 'overfit_check.csv'")
