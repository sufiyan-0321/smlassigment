"""
Session7.py — Complete Assignment Solutions (Questions 1 to 4)
Regression Evaluation, Residual Analysis, Error Bands & Overfitting Detection
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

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
# QUESTION 2:
# Load 'society_units.csv', split 70/30 with random_state=42, and fit two
# models: a simple one using flat_area_sqft and a multiple one using
# flat_area_sqft, occupants and ac_count. Save 'regression_metrics.csv' with
# MSE, RMSE (np.sqrt), MAE and R2 on the test set for both.
# ==============================================================================
print("=" * 72)
print("QUESTION 2: Simple vs Multiple LinearRegression -> 'regression_metrics.csv'")
print("=" * 72)

df = ensure_society_units()
train_df, test_df = train_test_split(df, test_size=0.30, random_state=42)

simple_cols = ["flat_area_sqft"]
multi_cols = ["flat_area_sqft", "occupants", "ac_count"]

y_train = train_df["monthly_units"]
y_test = test_df["monthly_units"]

simple_model = LinearRegression().fit(train_df[simple_cols], y_train)
multi_model = LinearRegression().fit(train_df[multi_cols], y_train)

pred_simple = simple_model.predict(test_df[simple_cols])
pred_multi = multi_model.predict(test_df[multi_cols])


def calc_metrics(name, y_true, y_pred):
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"model": name, "MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}


metrics_df = pd.DataFrame([
    calc_metrics("Simple LR (flat_area_sqft)", y_test, pred_simple),
    calc_metrics("Multiple LR (area + occupants + ac_count)", y_test, pred_multi),
])

metrics_path = os.path.join(BASE_DIR, "regression_metrics.csv")
metrics_df.to_csv(metrics_path, index=False)
print(metrics_df.to_string(index=False))
print("\nSaved metrics to 'regression_metrics.csv'")


# ==============================================================================
# QUESTION 3:
# Create a 2 x 2 figure 'residual_plots.png' with residuals against predicted
# values and a residual histogram for each of the two models, so the two models
# sit in separate columns. Draw a horizontal line at zero on both scatter
# plots, and give every panel a title naming the model.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 3: 2x2 Residual Plots -> 'residual_plots.png'")
print("=" * 72)

res_simple = y_test.to_numpy() - pred_simple
res_multi = y_test.to_numpy() - pred_multi

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# Column 0: Simple Linear Regression
axes[0, 0].scatter(pred_simple, res_simple, alpha=0.7, color="steelblue", edgecolors="white")
axes[0, 0].axhline(0, color="crimson", linestyle="--", linewidth=1.8)
axes[0, 0].set_title("Simple Linear Regression: Residuals vs Predicted")
axes[0, 0].set_xlabel("Predicted Monthly Units")
axes[0, 0].set_ylabel("Residual (Actual - Predicted)")
axes[0, 0].grid(True, linestyle=":", alpha=0.6)

axes[1, 0].hist(res_simple, bins=18, color="steelblue", edgecolor="black", alpha=0.8)
axes[1, 0].axvline(0, color="crimson", linestyle="--", linewidth=1.5)
axes[1, 0].set_title("Simple Linear Regression: Residual Histogram")
axes[1, 0].set_xlabel("Residual")
axes[1, 0].set_ylabel("Frequency")
axes[1, 0].grid(True, linestyle=":", alpha=0.6)

# Column 1: Multiple Linear Regression
axes[0, 1].scatter(pred_multi, res_multi, alpha=0.7, color="seagreen", edgecolors="white")
axes[0, 1].axhline(0, color="crimson", linestyle="--", linewidth=1.8)
axes[0, 1].set_title("Multiple Linear Regression: Residuals vs Predicted")
axes[0, 1].set_xlabel("Predicted Monthly Units")
axes[0, 1].set_ylabel("Residual (Actual - Predicted)")
axes[0, 1].grid(True, linestyle=":", alpha=0.6)

axes[1, 1].hist(res_multi, bins=18, color="seagreen", edgecolor="black", alpha=0.8)
axes[1, 1].axvline(0, color="crimson", linestyle="--", linewidth=1.5)
axes[1, 1].set_title("Multiple Linear Regression: Residual Histogram")
axes[1, 1].set_xlabel("Residual")
axes[1, 1].set_ylabel("Frequency")
axes[1, 1].grid(True, linestyle=":", alpha=0.6)

plt.suptitle("Residual Diagnostics: Simple vs. Multiple Linear Regression", fontsize=14, fontweight="bold")
plt.tight_layout()

residual_path = os.path.join(BASE_DIR, "residual_plots.png")
plt.savefig(residual_path, dpi=150)
plt.close()
print("Saved 2x2 residual figure to 'residual_plots.png'")


# ==============================================================================
# QUESTION 1:
# Take the better model and group its test-set absolute errors into three
# bands (under 10 units, 10 to 25 units, over 25 units). Save 'error_bands.csv'
# with the count and percentage of flats in each band, plus the RMSE as a
# percentage of the mean monthly_units.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 1: Better Model Test Error Bands -> 'error_bands.csv'")
print("=" * 72)

better_idx = int(metrics_df["RMSE"].idxmin())
better_name = metrics_df.loc[better_idx, "model"]
better_rmse = float(metrics_df.loc[better_idx, "RMSE"])
better_preds = pred_multi if better_idx == 1 else pred_simple

abs_errors = np.abs(y_test.to_numpy() - better_preds)
n_test = len(abs_errors)

count_under_10 = int(np.sum(abs_errors < 10))
count_10_to_25 = int(np.sum((abs_errors >= 10) & (abs_errors <= 25)))
count_over_25 = int(np.sum(abs_errors > 25))

mean_monthly_units = float(y_test.mean())
rmse_pct_of_mean = (better_rmse / mean_monthly_units) * 100.0

error_bands_df = pd.DataFrame([
    {
        "band": "under 10 units",
        "count": count_under_10,
        "percentage": round(count_under_10 / n_test * 100.0, 2),
        "rmse_pct_of_mean_units": round(rmse_pct_of_mean, 2),
    },
    {
        "band": "10 to 25 units",
        "count": count_10_to_25,
        "percentage": round(count_10_to_25 / n_test * 100.0, 2),
        "rmse_pct_of_mean_units": round(rmse_pct_of_mean, 2),
    },
    {
        "band": "over 25 units",
        "count": count_over_25,
        "percentage": round(count_over_25 / n_test * 100.0, 2),
        "rmse_pct_of_mean_units": round(rmse_pct_of_mean, 2),
    },
])

error_bands_path = os.path.join(BASE_DIR, "error_bands.csv")
error_bands_df.to_csv(error_bands_path, index=False)

print(f"Better Model: {better_name}")
print(f"Test RMSE: {better_rmse:.4f} | Mean Test monthly_units: {mean_monthly_units:.4f} | RMSE % of Mean: {rmse_pct_of_mean:.2f}%\n")
print(error_bands_df.to_string(index=False))
print("\nSaved error bands to 'error_bands.csv'")


# ==============================================================================
# QUESTION 4:
# Add 30 columns of pure noise named noise_1 to noise_30 with np.random.randn,
# train on only the first 60 rows and test on the last 90, and save
# 'overfit_detection.csv' with train and test R2 and RMSE for the clean and the
# noisy models. Constraint: use only LinearRegression, with no regularisation.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 4: Overfitting with 30 Noise Features -> 'overfit_detection.csv'")
print("=" * 72)

np.random.seed(42)
noisy_df = df.copy()
noise_cols = [f"noise_{i}" for i in range(1, 31)]
noise_matrix = np.random.randn(len(noisy_df), 30)
for idx, col in enumerate(noise_cols):
    noisy_df[col] = noise_matrix[:, idx]

train_60 = noisy_df.iloc[:60]
test_90 = noisy_df.iloc[-90:]

y_tr_60 = train_60["monthly_units"]
y_te_90 = test_90["monthly_units"]

clean_cols = ["flat_area_sqft", "occupants", "ac_count"]
noisy_cols = clean_cols + noise_cols

lr_clean = LinearRegression().fit(train_60[clean_cols], y_tr_60)
lr_noisy = LinearRegression().fit(train_60[noisy_cols], y_tr_60)


def eval_train_test(name, model_obj, cols):
    tr_pred = model_obj.predict(train_60[cols])
    te_pred = model_obj.predict(test_90[cols])
    return {
        "model": name,
        "train_R2": float(r2_score(y_tr_60, tr_pred)),
        "test_R2": float(r2_score(y_te_90, te_pred)),
        "train_RMSE": float(np.sqrt(mean_squared_error(y_tr_60, tr_pred))),
        "test_RMSE": float(np.sqrt(mean_squared_error(y_te_90, te_pred))),
    }


overfit_df = pd.DataFrame([
    eval_train_test("Clean Model (3 features)", lr_clean, clean_cols),
    eval_train_test("Noisy Model (3 + 30 noise features)", lr_noisy, noisy_cols),
])

overfit_path = os.path.join(BASE_DIR, "overfit_detection.csv")
overfit_df.to_csv(overfit_path, index=False)
print(overfit_df.to_string(index=False))
print("\nSaved overfitting check to 'overfit_detection.csv'")
