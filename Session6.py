"""
Session6.py — Complete Assignment Solutions (Questions 1 to 4)
Multiple Linear Regression, Normal Equation, VIF Multicollinearity & Feature Ranking
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def ensure_society_units():
    """Load 'society_units.csv', or generate 300 flats first if missing."""
    csv_path = os.path.join(BASE_DIR, "society_units.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)

    print("[Setup] 'society_units.csv' not found — generating 300 flats first...")
    np.random.seed(42)
    n_flats = 300
    flat_area_sqft = np.round(np.random.uniform(500, 1800, size=n_flats), 1)
    carpet_area_sqft = np.round(flat_area_sqft * np.random.uniform(0.75, 0.90, size=n_flats), 1)
    occupants = np.random.randint(1, 7, size=n_flats)
    ac_count = np.random.randint(0, 4, size=n_flats)
    noise = np.random.normal(0, 25, size=n_flats)

    monthly_units = np.round(
        40 + 0.12 * flat_area_sqft + 14 * occupants + 18 * ac_count + noise,
        2,
    )

    df_gen = pd.DataFrame({
        "flat_area_sqft": flat_area_sqft,
        "carpet_area_sqft": carpet_area_sqft,
        "occupants": occupants,
        "ac_count": ac_count,
        "monthly_units": monthly_units,
    })
    df_gen.to_csv(csv_path, index=False)
    print(f"Saved {len(df_gen)} flats to 'society_units.csv'")
    return df_gen


# ==============================================================================
# QUESTION 1:
# Load 'society_units.csv', split 80/20 with random_state=42, and fit a
# LinearRegression on flat_area_sqft, carpet_area_sqft, occupants and ac_count.
# Save 'coef_table.csv' with the intercept and each coefficient, plus a column
# stating the change in monthly_units for one extra unit of that feature.
# ==============================================================================
print("=" * 72)
print("QUESTION 1: Multiple LinearRegression & 'coef_table.csv'")
print("=" * 72)

df = ensure_society_units()
features = ["flat_area_sqft", "carpet_area_sqft", "occupants", "ac_count"]

X = df[features]
y = df["monthly_units"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train, y_train)

unit_descriptions = {
    "intercept": f"Baseline monthly_units when all features are 0 ({lr.intercept_:.4f} units)",
    "flat_area_sqft": f"monthly_units changes by {lr.coef_[0]:+.4f} per +1 sq ft of flat_area_sqft",
    "carpet_area_sqft": f"monthly_units changes by {lr.coef_[1]:+.4f} per +1 sq ft of carpet_area_sqft",
    "occupants": f"monthly_units changes by {lr.coef_[2]:+.4f} per +1 occupant",
    "ac_count": f"monthly_units changes by {lr.coef_[3]:+.4f} per +1 AC unit",
}

coef_table = pd.DataFrame({
    "term": ["intercept"] + features,
    "coefficient": [float(lr.intercept_)] + [float(c) for c in lr.coef_],
    "change_per_extra_unit": [unit_descriptions["intercept"]] + [unit_descriptions[f] for f in features],
})

coef_table_path = os.path.join(BASE_DIR, "coef_table.csv")
coef_table.to_csv(coef_table_path, index=False)
print(coef_table.to_string(index=False))
print("\nSaved table to 'coef_table.csv'")


# ==============================================================================
# QUESTION 2:
# Build the design matrix with a leading column of ones in NumPy, and compute
# the coefficients from the training rows as np.linalg.solve(X.T @ X, X.T @ y).
# Check with np.allclose(..., atol=1e-6) that they match the intercept and
# coefficients from LinearRegression, and save the result as
# 'matrix_vs_sklearn.csv'.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 2: Normal Equation vs Sklearn LinearRegression")
print("=" * 72)

X_design = np.column_stack([np.ones(len(X_train)), X_train.to_numpy()])
y_train_vec = y_train.to_numpy()

theta_normal = np.linalg.solve(X_design.T @ X_design, X_design.T @ y_train_vec)
sklearn_params = np.concatenate([[lr.intercept_], lr.coef_])

matches = bool(np.allclose(theta_normal, sklearn_params, atol=1e-6))
assert matches, "Normal equation and sklearn coefficients do not match!"

matrix_vs_sklearn = pd.DataFrame({
    "term": ["intercept"] + features,
    "normal_equation": theta_normal,
    "sklearn_lr": sklearn_params,
    "abs_diff": np.abs(theta_normal - sklearn_params),
    "allclose_atol_1e_6": matches,
})

matrix_csv_path = os.path.join(BASE_DIR, "matrix_vs_sklearn.csv")
matrix_vs_sklearn.to_csv(matrix_csv_path, index=False)
print(matrix_vs_sklearn.to_string(index=False))
print(f"\nnp.allclose(..., atol=1e-6): {matches}")
print("Saved comparison to 'matrix_vs_sklearn.csv'")


# ==============================================================================
# QUESTION 3:
# Calculate the VIF of every feature with variance_inflation_factor from
# statsmodels on a DataFrame with a constant column added. Drop the feature
# with the highest VIF, refit, and save 'vif_before_after.csv' with VIF values
# and the mean squared error (computed by hand with NumPy) before and after
# the drop.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 3: VIF Multicollinearity Check & Feature Drop")
print("=" * 72)

def compute_vif_dict(df_features):
    X_const = sm.add_constant(df_features, has_constant="add")
    vifs = {}
    for idx, col in enumerate(X_const.columns):
        if col == "const":
            continue
        vifs[col] = float(variance_inflation_factor(X_const.values, idx))
    return vifs

def manual_mse(y_true, y_pred):
    return float(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))

vif_before = compute_vif_dict(X_train)
mse_train_before = manual_mse(y_train, lr.predict(X_train))
mse_test_before = manual_mse(y_test, lr.predict(X_test))

highest_vif_feature = max(vif_before, key=vif_before.get)
reduced_features = [f for f in features if f != highest_vif_feature]

lr_reduced = LinearRegression()
lr_reduced.fit(X_train[reduced_features], y_train)

vif_after = compute_vif_dict(X_train[reduced_features])
mse_train_after = manual_mse(y_train, lr_reduced.predict(X_train[reduced_features]))
mse_test_after = manual_mse(y_test, lr_reduced.predict(X_test[reduced_features]))

vif_rows = []
for f in features:
    vif_rows.append({
        "feature": f,
        "vif_before": vif_before[f],
        "vif_after": vif_after.get(f, np.nan),
        "dropped": f == highest_vif_feature,
        "train_mse_before": mse_train_before,
        "test_mse_before": mse_test_before,
        "train_mse_after": mse_train_after,
        "test_mse_after": mse_test_after,
    })

vif_df = pd.DataFrame(vif_rows)
vif_csv_path = os.path.join(BASE_DIR, "vif_before_after.csv")
vif_df.to_csv(vif_csv_path, index=False)

print(f"Dropped feature with highest VIF: {highest_vif_feature} (VIF={vif_before[highest_vif_feature]:.4f})")
print(f"MSE Before Drop -> Train: {mse_train_before:.4f}, Test: {mse_test_before:.4f}")
print(f"MSE After Drop  -> Train: {mse_train_after:.4f}, Test: {mse_test_after:.4f}\n")
print(vif_df[["feature", "vif_before", "vif_after", "dropped"]].to_string(index=False))
print("\nSaved VIF & MSE report to 'vif_before_after.csv'")


# ==============================================================================
# QUESTION 4:
# Fit StandardScaler on the training rows, refit the reduced model on
# standardised features, and draw a bar chart 'feature_ranking.png' of the
# absolute standardised coefficients in descending order. Save the model as
# 'society_multi_model.joblib'.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 4: Standardised Feature Ranking & 'society_multi_model.joblib'")
print("=" * 72)

scaler = StandardScaler()
X_train_reduced_scaled = scaler.fit_transform(X_train[reduced_features])

lr_scaled = LinearRegression()
lr_scaled.fit(X_train_reduced_scaled, y_train)

ranking_df = pd.DataFrame({
    "feature": reduced_features,
    "std_coef": lr_scaled.coef_,
    "abs_std_coef": np.abs(lr_scaled.coef_),
}).sort_values(by="abs_std_coef", ascending=False).reset_index(drop=True)

print(ranking_df.to_string(index=False))

plt.figure(figsize=(8, 5))
bars = plt.bar(
    ranking_df["feature"],
    ranking_df["abs_std_coef"],
    color=["#2563eb", "#059669", "#d97706"],
    edgecolor="black",
    alpha=0.88,
)
for bar, val in zip(bars, ranking_df["abs_std_coef"]):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.8,
        f"{val:.2f}",
        ha="center",
        va="bottom",
        fontweight="bold",
    )

plt.title("Standardised Feature Importance Ranking (Descending |Coefficient|)")
plt.xlabel("Feature")
plt.ylabel("Absolute Standardised Coefficient")
plt.ylim(0, ranking_df["abs_std_coef"].max() * 1.18)
plt.grid(axis="y", linestyle=":", alpha=0.6)
plt.tight_layout()

ranking_fig_path = os.path.join(BASE_DIR, "feature_ranking.png")
plt.savefig(ranking_fig_path, dpi=150)
plt.close()

model_bundle = {
    "features": reduced_features,
    "scaler": scaler,
    "model": lr_scaled,
}
model_path = os.path.join(BASE_DIR, "society_multi_model.joblib")
joblib.dump(model_bundle, model_path)

print("\nSaved bar chart to 'feature_ranking.png'")
print("Saved standardised reduced model to 'society_multi_model.joblib'")
