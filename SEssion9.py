"""
SEssion9.py — Complete Assignment Solutions (Questions 1 to 4)
Regularisation: LinearRegression vs Ridge vs Lasso vs ElasticNet (MPG Dataset)
"""

import os
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


# ==============================================================================
# QUESTION 1:
# In a notebook named 'mpg_regularization.ipynb', load sns.load_dataset('mpg'),
# drop missing rows, and build features from horsepower, weight, displacement
# and acceleration with PolynomialFeatures(degree=3, include_bias=False),
# giving 34 columns. Split 75/25 with random_state=42, fit StandardScaler on
# the training rows, and train an unregularised LinearRegression. Report train
# and test RMSE.
# ==============================================================================
print("=" * 72)
print("QUESTION 1: PolynomialFeatures (34 cols) + Unregularised LinearRegression")
print("=" * 72)

df = sns.load_dataset("mpg").dropna().reset_index(drop=True)
feature_cols = ["horsepower", "weight", "displacement", "acceleration"]
X_raw = df[feature_cols].to_numpy()
y = df["mpg"].to_numpy()

poly = PolynomialFeatures(degree=3, include_bias=False)
X_poly = poly.fit_transform(X_raw)
assert X_poly.shape[1] == 34, f"Expected 34 columns, got {X_poly.shape[1]}"

X_train, X_test, y_train, y_test = train_test_split(
    X_poly, y, test_size=0.25, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr = LinearRegression()
lr.fit(X_train_scaled, y_train)

lr_train_rmse = rmse(y_train, lr.predict(X_train_scaled))
lr_test_rmse = rmse(y_test, lr.predict(X_test_scaled))

print(f"Polynomial feature shape : {X_poly.shape} (Train: {X_train_scaled.shape}, Test: {X_test_scaled.shape})")
print(f"LinearRegression Train RMSE: {lr_train_rmse:.4f}")
print(f"LinearRegression Test  RMSE: {lr_test_rmse:.4f}")


# ==============================================================================
# QUESTION 2:
# Fit Ridge(alpha=1.0), Lasso(alpha=0.1, max_iter=10000) and
# ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000) on the same scaled
# features. Save 'regularization_compare.csv' with train RMSE, test RMSE and
# the number of coefficients exactly equal to zero for all four models,
# including the unregularised one.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 2: Ridge, Lasso & ElasticNet Comparison -> 'regularization_compare.csv'")
print("=" * 72)

models = {
    "LinearRegression": lr,
    "Ridge(alpha=1.0)": Ridge(alpha=1.0),
    "Lasso(alpha=0.1)": Lasso(alpha=0.1, max_iter=10000),
    "ElasticNet(alpha=0.1, l1=0.5)": ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000),
}

compare_rows = []
for name, model in models.items():
    if name != "LinearRegression":
        model.fit(X_train_scaled, y_train)
    tr_rmse = rmse(y_train, model.predict(X_train_scaled))
    te_rmse = rmse(y_test, model.predict(X_test_scaled))
    zero_coefs = int(np.sum(model.coef_ == 0))
    compare_rows.append({
        "model": name,
        "train_rmse": tr_rmse,
        "test_rmse": te_rmse,
        "zero_coefs": zero_coefs,
    })

compare_df = pd.DataFrame(compare_rows)
compare_path = os.path.join(BASE_DIR, "regularization_compare.csv")
compare_df.to_csv(compare_path, index=False)
print(compare_df.to_string(index=False))
print("\nSaved comparison table to 'regularization_compare.csv'")


# ==============================================================================
# QUESTION 3:
# Plot the sorted absolute coefficients of the four models as lines on one
# chart, using a log scale on the y-axis with a small constant added to avoid
# zeros, and save it as 'coef_shrinkage.png'. Hint: use np.abs(model.coef_)
# and add 1e-6 before the log scale.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 3: Sorted |Coefficients| Shrinkage -> 'coef_shrinkage.png'")
print("=" * 72)

plt.figure(figsize=(9.5, 5.5))
for name, model in models.items():
    sorted_abs = np.sort(np.abs(model.coef_)) + 1e-6
    plt.plot(range(1, len(sorted_abs) + 1), sorted_abs, marker="o", markersize=4, linewidth=2, label=name)

plt.yscale("log")
plt.xlabel("Coefficient Index (Sorted by Magnitude)")
plt.ylabel("|Coefficient| + 1e-6 (Log Scale)")
plt.title("Coefficient Shrinkage Comparison Across Regularisation Methods")
plt.legend()
plt.grid(True, which="both", linestyle=":", alpha=0.6)
plt.tight_layout()

shrinkage_path = os.path.join(BASE_DIR, "coef_shrinkage.png")
plt.savefig(shrinkage_path, dpi=150)
plt.close()
print("Saved shrinkage chart to 'coef_shrinkage.png'")


# ==============================================================================
# QUESTION 4:
# Sweep Lasso over 20 alphas from np.logspace(-3, 1, 20) with max_iter=50000.
# Plot the number of non-zero coefficients and the test RMSE against alpha in
# a two-panel figure 'lasso_alpha_sweep.png', pick the alpha with the lowest
# test RMSE, and save that model as 'mpg_lasso.joblib'.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 4: Lasso Alpha Sweep -> 'lasso_alpha_sweep.png' & 'mpg_lasso.joblib'")
print("=" * 72)

alphas = np.logspace(-3, 1, 20)
non_zero_counts = []
test_rmses = []
lasso_models = []

for a in alphas:
    m_lasso = Lasso(alpha=float(a), max_iter=50000)
    m_lasso.fit(X_train_scaled, y_train)
    te_r = rmse(y_test, m_lasso.predict(X_test_scaled))
    nz = int(np.sum(m_lasso.coef_ != 0))
    non_zero_counts.append(nz)
    test_rmses.append(te_r)
    lasso_models.append(m_lasso)

best_idx = int(np.argmin(test_rmses))
best_alpha = float(alphas[best_idx])
best_test_rmse = float(test_rmses[best_idx])
best_nonzero = int(non_zero_counts[best_idx])
best_lasso_model = lasso_models[best_idx]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.plot(alphas, non_zero_counts, marker="o", linewidth=2, color="steelblue")
ax1.axvline(best_alpha, color="crimson", linestyle="--", label=f"Best alpha={best_alpha:.4f}")
ax1.set_xscale("log")
ax1.set_xlabel("Alpha (Log Scale)")
ax1.set_ylabel("Number of Non-Zero Coefficients")
ax1.set_title("Lasso Sparsity vs. Alpha")
ax1.legend()
ax1.grid(True, which="both", linestyle=":", alpha=0.6)

ax2.plot(alphas, test_rmses, marker="s", linewidth=2, color="seagreen")
ax2.scatter([best_alpha], [best_test_rmse], color="crimson", s=90, zorder=5,
            label=f"Lowest RMSE={best_test_rmse:.4f} (alpha={best_alpha:.4f})")
ax2.set_xscale("log")
ax2.set_xlabel("Alpha (Log Scale)")
ax2.set_ylabel("Test RMSE (MPG)")
ax2.set_title("Lasso Test RMSE vs. Alpha")
ax2.legend()
ax2.grid(True, which="both", linestyle=":", alpha=0.6)

plt.suptitle("Lasso Alpha Sweep (20 Values: 10^-3 to 10^1)", fontsize=13, fontweight="bold")
plt.tight_layout()
sweep_fig_path = os.path.join(BASE_DIR, "lasso_alpha_sweep.png")
plt.savefig(sweep_fig_path, dpi=150)
plt.close()

model_path = os.path.join(BASE_DIR, "mpg_lasso.joblib")
joblib.dump(best_lasso_model, model_path)

print(f"Best alpha          : {best_alpha:.6f}")
print(f"Lowest Test RMSE    : {best_test_rmse:.4f}")
print(f"Non-zero coefs      : {best_nonzero} / 34")
print("Saved sweep figure to 'lasso_alpha_sweep.png'")
print("Saved best Lasso model to 'mpg_lasso.joblib'")
