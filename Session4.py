"""
Session4.py — Complete Assignment Solutions (Questions 1 to 4)
Outlier Capping, Scaling Comparison, Feature Selection & Sklearn Pipeline
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def ensure_preprocessed_files():
    """Load bike_prep_train.csv & bike_prep_test.csv, or generate them first if missing."""
    train_path = os.path.join(BASE_DIR, "bike_prep_train.csv")
    test_path = os.path.join(BASE_DIR, "bike_prep_test.csv")

    if os.path.exists(train_path) and os.path.exists(test_path):
        return pd.read_csv(train_path), pd.read_csv(test_path)

    print("[Setup] 'bike_prep_train.csv' / 'bike_prep_test.csv' not found — generating 400 listings first...")
    np.random.seed(42)
    n_rows = 400
    brands = ["Honda", "Hero", "Bajaj", "TVS", "Suzuki"]
    fuels = ["Petrol", "Electric"]
    cities = ["Ahmedabad", "Surat", "Vadodara", "Rajkot"]
    grades = ["Poor", "Fair", "Good", "Excellent"]

    brand_col = np.random.choice(brands, size=n_rows)
    fuel_col = np.random.choice(fuels, size=n_rows, p=[0.82, 0.18])
    city_col = np.random.choice(cities, size=n_rows)
    condition_col = np.random.choice(grades, size=n_rows, p=[0.12, 0.28, 0.40, 0.20])
    age_col = np.random.randint(1, 13, size=n_rows).astype(float)
    km_col = np.random.randint(1500, 85000, size=n_rows).astype(float)

    # 8 listings with km_driven > 250000
    outlier_idx = np.random.choice(n_rows, size=8, replace=False)
    km_col[outlier_idx] = np.random.randint(255000, 420000, size=8).astype(float)

    grade_bonus = pd.Series(condition_col).map({
        "Poor": -8000, "Fair": 0, "Good": 9000, "Excellent": 18000
    }).to_numpy()
    fuel_bonus = np.where(fuel_col == "Electric", 14000, 0)
    noise = np.random.normal(0, 4000, size=n_rows)

    price_col = np.round(
        np.clip(
            95000 - 4800 * age_col - 0.12 * np.minimum(km_col, 120000) + grade_bonus + fuel_bonus + noise,
            15000,
            180000,
        ),
        -2,
    )

    raw_df = pd.DataFrame({
        "brand": brand_col,
        "fuel": fuel_col,
        "city": city_col,
        "condition_grade": condition_col,
        "age_years": age_col,
        "km_driven": km_col,
        "price_inr": price_col,
    })

    # Keep the 8 extreme km_driven values intact while blanking ~8% of the rest if desired,
    # or blank uniformly — ensure all 8 >250k stay present or re-assert.
    non_outlier_idx = np.setdiff1d(np.arange(n_rows), outlier_idx)
    for col, frac in [("km_driven", 0.08), ("age_years", 0.05), ("condition_grade", 0.10), ("brand", 0.04)]:
        pool = non_outlier_idx if col == "km_driven" else np.arange(n_rows)
        missing_idx = np.random.choice(pool, size=int(round(frac * n_rows)), replace=False)
        raw_df.loc[missing_idx, col] = np.nan

    train_raw, test_raw = train_test_split(raw_df, test_size=0.2, random_state=42)

    preprocessor = ColumnTransformer(
        transformers=[
            ("km", SimpleImputer(strategy="median"), ["km_driven"]),
            ("age", SimpleImputer(strategy="mean"), ["age_years"]),
            ("cond", Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                ("encoder", OrdinalEncoder(categories=[["Unknown", "Poor", "Fair", "Good", "Excellent"]])),
            ]), ["condition_grade"]),
            ("nom", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), ["brand", "fuel", "city"]),
        ],
        verbose_feature_names_out=False,
    )

    feature_cols = ["km_driven", "age_years", "condition_grade", "brand", "fuel", "city"]
    X_train_prep = preprocessor.fit_transform(train_raw[feature_cols])
    X_test_prep = preprocessor.transform(test_raw[feature_cols])
    col_names = list(preprocessor.get_feature_names_out())

    prep_train = pd.DataFrame(X_train_prep, columns=col_names)
    prep_test = pd.DataFrame(X_test_prep, columns=col_names)

    _, qcut_bins = pd.qcut(train_raw["price_inr"], q=3, labels=["Low", "Medium", "High"], retbins=True)
    safe_bins = qcut_bins.copy()
    safe_bins[0] = -np.inf
    safe_bins[-1] = np.inf

    le = LabelEncoder()
    train_bands = pd.cut(train_raw["price_inr"], bins=safe_bins, labels=["Low", "Medium", "High"])
    test_bands = pd.cut(test_raw["price_inr"], bins=safe_bins, labels=["Low", "Medium", "High"])

    prep_train["price_inr"] = train_raw["price_inr"].to_numpy()
    prep_train["price_band"] = le.fit_transform(train_bands)
    prep_test["price_inr"] = test_raw["price_inr"].to_numpy()
    prep_test["price_band"] = le.transform(test_bands)

    prep_train.to_csv(train_path, index=False)
    prep_test.to_csv(test_path, index=False)
    return prep_train, prep_test


# ==============================================================================
# QUESTION 3:
# Load 'bike_prep_train.csv' and 'bike_prep_test.csv' from your preprocessing
# work, and find outliers in km_driven using the IQR rule (1.5 x IQR) and the
# Z-score rule (absolute z above 3), printing the count from each. Cap values
# at the IQR fences computed on the training rows, apply the same fences to
# the test rows, and save 'bike_capped_train.csv' and 'bike_capped_test.csv'.
# ==============================================================================
print("=" * 72)
print("QUESTION 3: Outlier Detection (IQR & Z-Score) & Capping km_driven")
print("=" * 72)

train_df, test_df = ensure_preprocessed_files()

# Handle either clean 'km_driven' or ColumnTransformer-prefixed 'km__km_driven'
km_col = "km_driven" if "km_driven" in train_df.columns else "km__km_driven"
age_col = "age_years" if "age_years" in train_df.columns else "age__age_years"

km_train = train_df[km_col]

# 1. IQR Rule (1.5 * IQR) on training rows
q1 = km_train.quantile(0.25)
q3 = km_train.quantile(0.75)
iqr = q3 - q1
lower_fence = q1 - 1.5 * iqr
upper_fence = q3 + 1.5 * iqr

iqr_outliers_train = int(((km_train < lower_fence) | (km_train > upper_fence)).sum())
iqr_outliers_test = int(((test_df[km_col] < lower_fence) | (test_df[km_col] > upper_fence)).sum())

# 2. Z-score Rule (|z| > 3) using training mean and std
km_mean = km_train.mean()
km_std = km_train.std(ddof=0)
z_train = (km_train - km_mean) / km_std
z_test = (test_df[km_col] - km_mean) / km_std

z_outliers_train = int((np.abs(z_train) > 3).sum())
z_outliers_test = int((np.abs(z_test) > 3).sum())

print(f"IQR Fences (train)       : [{lower_fence:.2f}, {upper_fence:.2f}]")
print(f"IQR Outliers (1.5 x IQR) : train={iqr_outliers_train}, test={iqr_outliers_test}, total={iqr_outliers_train + iqr_outliers_test}")
print(f"Z-score Outliers (|z|>3) : train={z_outliers_train}, test={z_outliers_test}, total={z_outliers_train + z_outliers_test}")

capped_train_df = train_df.copy()
capped_test_df = test_df.copy()

capped_train_df[km_col] = np.clip(capped_train_df[km_col], lower_fence, upper_fence)
capped_test_df[km_col] = np.clip(capped_test_df[km_col], lower_fence, upper_fence)

capped_train_path = os.path.join(BASE_DIR, "bike_capped_train.csv")
capped_test_path = os.path.join(BASE_DIR, "bike_capped_test.csv")
capped_train_df.to_csv(capped_train_path, index=False)
capped_test_df.to_csv(capped_test_path, index=False)
print("Saved 'bike_capped_train.csv' and 'bike_capped_test.csv'")


# ==============================================================================
# QUESTION 4:
# Scale km_driven and age_years twice, with StandardScaler and with MinMaxScaler,
# fitting on the training rows only. Save a 2 x 3 grid of histograms (raw,
# standardised, min-max) as 'scaling_compare.png', and print the mean, standard
# deviation, minimum and maximum of each scaled version.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 4: StandardScaler vs MinMaxScaler & 'scaling_compare.png'")
print("=" * 72)

scale_cols = [km_col, age_col]
std_scaler = StandardScaler()
mm_scaler = MinMaxScaler()

train_std = std_scaler.fit_transform(capped_train_df[scale_cols])
train_mm = mm_scaler.fit_transform(capped_train_df[scale_cols])

for idx, name in enumerate(["km_driven", "age_years"]):
    print(
        f"StandardScaler [{name:<9}] -> "
        f"mean={train_std[:, idx].mean():.6f}, std={train_std[:, idx].std():.6f}, "
        f"min={train_std[:, idx].min():.4f}, max={train_std[:, idx].max():.4f}"
    )
    print(
        f"MinMaxScaler   [{name:<9}] -> "
        f"mean={train_mm[:, idx].mean():.6f}, std={train_mm[:, idx].std():.6f}, "
        f"min={train_mm[:, idx].min():.4f}, max={train_mm[:, idx].max():.4f}"
    )

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
row_labels = ["km_driven", "age_years"]
raw_vals = [capped_train_df[km_col].to_numpy(), capped_train_df[age_col].to_numpy()]

for r in range(2):
    panels = [
        (raw_vals[r], f"{row_labels[r]} — Raw (Capped)", "steelblue"),
        (train_std[:, r], f"{row_labels[r]} — StandardScaler", "darkorange"),
        (train_mm[:, r], f"{row_labels[r]} — MinMaxScaler", "seagreen"),
    ]
    for c, (vals, title, color) in enumerate(panels):
        axes[r, c].hist(vals, bins=20, color=color, edgecolor="black", alpha=0.8)
        axes[r, c].set_title(title)
        axes[r, c].set_ylabel("Count")
        axes[r, c].grid(True, linestyle=":", alpha=0.5)

plt.suptitle("Feature Scaling Comparison (Train Set)", fontsize=14, fontweight="bold")
plt.tight_layout()
scaling_fig_path = os.path.join(BASE_DIR, "scaling_compare.png")
plt.savefig(scaling_fig_path, dpi=150)
plt.close()
print("Saved 2x3 histogram grid to 'scaling_compare.png'")


# ==============================================================================
# QUESTION 1:
# Select features for predicting price_inr in three ways on the training rows:
# absolute correlation above 0.1, RFE with LinearRegression keeping 5 features,
# and RandomForestRegressor(n_estimators=100, random_state=42) importances.
# Save a table 'selected_features.csv' that shows which features each method
# keeps. Constraint: use the forest only to read feature_importances_.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 1: Feature Selection (Correlation, RFE, RandomForest Importances)")
print("=" * 72)

target_cols = [c for c in ["price_inr", "price_band"] if c in capped_train_df.columns]
feature_names = [c for c in capped_train_df.columns if c not in target_cols]

X_train_fs = capped_train_df[feature_names]
y_train_fs = capped_train_df["price_inr"]

# 1. Absolute correlation > 0.1
abs_corr = X_train_fs.apply(lambda col: abs(col.corr(y_train_fs))).fillna(0.0)
keep_corr = abs_corr > 0.1

# 2. RFE with LinearRegression (scaled inputs for fair linear ranking) keeping 5 features
X_train_scaled_fs = StandardScaler().fit_transform(X_train_fs)
rfe = RFE(estimator=LinearRegression(), n_features_to_select=5)
rfe.fit(X_train_scaled_fs, y_train_fs)
keep_rfe = rfe.support_

# 3. RandomForestRegressor importances (used ONLY to read feature_importances_)
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train_fs, y_train_fs)
rf_importances = rf.feature_importances_
keep_rf = rf_importances >= np.mean(rf_importances)

selected_df = pd.DataFrame({
    "feature": feature_names,
    "abs_corr": np.round(abs_corr.values, 4),
    "keep_corr_gt_0_1": keep_corr.values,
    "rfe_rank": rfe.ranking_,
    "keep_rfe_top5": keep_rfe,
    "rf_importance": np.round(rf_importances, 4),
    "keep_rf_above_mean": keep_rf,
})

selected_path = os.path.join(BASE_DIR, "selected_features.csv")
selected_df.to_csv(selected_path, index=False)
print(selected_df.to_string(index=False))
print("\nSaved feature selection table to 'selected_features.csv'")


# ==============================================================================
# QUESTION 2:
# Build a scikit-learn Pipeline of StandardScaler and RFE(LinearRegression(),
# n_features_to_select=5) fitted on the capped training rows. Transform both
# sets and save 'bike_ready_train.csv' and 'bike_ready_test.csv', then save
# the fitted pipeline as 'bike_prep_pipeline.joblib'. Check that the test set
# has 5 columns.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 2: Sklearn Pipeline (StandardScaler + RFE) & Joblib Export")
print("=" * 72)

X_train_pipe = capped_train_df[feature_names]
y_train_pipe = capped_train_df["price_inr"]
X_test_pipe = capped_test_df[feature_names]

prep_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("rfe", RFE(estimator=LinearRegression(), n_features_to_select=5)),
])

X_ready_train = prep_pipeline.fit_transform(X_train_pipe, y_train_pipe)
X_ready_test = prep_pipeline.transform(X_test_pipe)

selected_mask = prep_pipeline.named_steps["rfe"].support_
selected_cols = [col for col, keep in zip(feature_names, selected_mask) if keep]

ready_train_df = pd.DataFrame(X_ready_train, columns=selected_cols)
ready_test_df = pd.DataFrame(X_ready_test, columns=selected_cols)

ready_train_path = os.path.join(BASE_DIR, "bike_ready_train.csv")
ready_test_path = os.path.join(BASE_DIR, "bike_ready_test.csv")
pipeline_path = os.path.join(BASE_DIR, "bike_prep_pipeline.joblib")

ready_train_df.to_csv(ready_train_path, index=False)
ready_test_df.to_csv(ready_test_path, index=False)
joblib.dump(prep_pipeline, pipeline_path)

loaded_test = pd.read_csv(ready_test_path)
assert loaded_test.shape[1] == 5, f"Expected 5 columns, got {loaded_test.shape[1]}"

print("Selected 5 pipeline columns:", selected_cols)
print(f"Saved 'bike_ready_train.csv' | shape={ready_train_df.shape}")
print(f"Saved 'bike_ready_test.csv'  | shape={loaded_test.shape} (5 columns verified!)")
print("Saved fitted pipeline to 'bike_prep_pipeline.joblib'")
