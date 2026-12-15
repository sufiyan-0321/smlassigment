"""
Session8.py — Complete Assignment Solutions (Questions 1 to 4)
Polynomial Regression, Pipeline Degrees 1-10 & Coefficient Explosion (MPG Dataset)
"""

import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_mpg_data():
    """Load seaborn 'mpg' dataset (with local fallback cache if offline)."""
    local_cache = os.path.join(BASE_DIR, "mpg_cached.csv")
    try:
        df_mpg = sns.load_dataset("mpg")
    except Exception:
        if os.path.exists(local_cache):
            df_mpg = pd.read_csv(local_cache)
        else:
            raise
    return df_mpg.dropna().reset_index(drop=True)


# ==============================================================================
# QUESTION 1:
# Load sns.load_dataset('mpg') in a notebook named 'mpg_polynomial.ipynb' and
# drop rows with missing values. Split 75/25 with random_state=42, fit a
# straight-line LinearRegression of mpg on horsepower, and print train and test
# RMSE and R2. Save a scatter plot with the fitted line as 'mpg_linear_fit.png'.
# ==============================================================================
print("=" * 72)
print("QUESTION 1: Linear Fit of mpg on horsepower -> 'mpg_linear_fit.png'")
print("=" * 72)

df = load_mpg_data()
X = df[["horsepower"]].to_numpy()
y = df["mpg"].to_numpy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

lin_model = LinearRegression()
lin_model.fit(X_train, y_train)

train_pred_lin = lin_model.predict(X_train)
test_pred_lin = lin_model.predict(X_test)

train_rmse_lin = float(np.sqrt(mean_squared_error(y_train, train_pred_lin)))
test_rmse_lin = float(np.sqrt(mean_squared_error(y_test, test_pred_lin)))
train_r2_lin = float(r2_score(y_train, train_pred_lin))
test_r2_lin = float(r2_score(y_test, test_pred_lin))

print(f"Dataset rows after dropna(): {len(df)} (Train: {len(X_train)}, Test: {len(X_test)})")
print(f"Train RMSE: {train_rmse_lin:.4f} | Train R2: {train_r2_lin:.4f}")
print(f"Test  RMSE: {test_rmse_lin:.4f} | Test  R2: {test_r2_lin:.4f}")

x_grid = np.linspace(X.min(), X.max(), 200).reshape(-1, 1)
y_grid_lin = lin_model.predict(x_grid)

plt.figure(figsize=(8.5, 5.5))
plt.scatter(X_train, y_train, alpha=0.55, color="steelblue", label="Train Data")
plt.scatter(X_test, y_test, alpha=0.75, color="darkorange", label="Test Data")
plt.plot(x_grid, y_grid_lin, color="crimson", linewidth=2.5, label="Linear Fit (Degree 1)")
plt.title("MPG vs. Horsepower — Linear Regression Fit")
plt.xlabel("Horsepower")
plt.ylabel("Miles Per Gallon (MPG)")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "mpg_linear_fit.png"), dpi=150)
plt.close()
print("Saved plot to 'mpg_linear_fit.png'")


# ==============================================================================
# QUESTION 2:
# Use PolynomialFeatures(degree=2, include_bias=False) and then degree 3 on
# horsepower, fit a LinearRegression on each, and plot the linear, quadratic
# and cubic fitted curves over the test points in 'mpg_curves.png'. Hint: draw
# each curve from an np.linspace grid, transformed with the same
# PolynomialFeatures object.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 2: Linear, Quadratic & Cubic Curves -> 'mpg_curves.png'")
print("=" * 72)

poly2 = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly2 = poly2.fit_transform(X_train)
X_test_poly2 = poly2.transform(X_test)
model_poly2 = LinearRegression().fit(X_train_poly2, y_train)
y_grid_poly2 = model_poly2.predict(poly2.transform(x_grid))

poly3 = PolynomialFeatures(degree=3, include_bias=False)
X_train_poly3 = poly3.fit_transform(X_train)
X_test_poly3 = poly3.transform(X_test)
model_poly3 = LinearRegression().fit(X_train_poly3, y_train)
y_grid_poly3 = model_poly3.predict(poly3.transform(x_grid))

test_rmse_2 = float(np.sqrt(mean_squared_error(y_test, model_poly2.predict(X_test_poly2))))
test_rmse_3 = float(np.sqrt(mean_squared_error(y_test, model_poly3.predict(X_test_poly3))))
print(f"Degree 1 Test RMSE: {test_rmse_lin:.4f}")
print(f"Degree 2 Test RMSE: {test_rmse_2:.4f}")
print(f"Degree 3 Test RMSE: {test_rmse_3:.4f}")

plt.figure(figsize=(9, 5.5))
plt.scatter(X_test, y_test, color="slateGray", alpha=0.75, edgecolor="white", s=55, label="Test Points")
plt.plot(x_grid, y_grid_lin, color="crimson", linewidth=2.2, linestyle="--", label="Linear (Degree 1)")
plt.plot(x_grid, y_grid_poly2, color="seagreen", linewidth=2.4, label="Quadratic (Degree 2)")
plt.plot(x_grid, y_grid_poly3, color="navy", linewidth=2.4, label="Cubic (Degree 3)")
plt.title("MPG vs. Horsepower: Linear, Quadratic & Cubic Fits on Test Data")
plt.xlabel("Horsepower")
plt.ylabel("Miles Per Gallon (MPG)")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "mpg_curves.png"), dpi=150)
plt.close()
print("Saved curves chart to 'mpg_curves.png'")


# ==============================================================================
# QUESTION 3:
# Build a Pipeline of StandardScaler, PolynomialFeatures(include_bias=False)
# and LinearRegression, and loop it over degrees 1 to 10. Save
# 'degree_scores.csv' with train and test RMSE for each degree, and plot both
# against degree in 'degree_curve.png'. Constraint: do not use Ridge or Lasso yet.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 3: Pipeline Loop (Degrees 1 to 10) -> 'degree_scores.csv' & 'degree_curve.png'")
print("=" * 72)

score_rows = []
coef_rows = []

for deg in range(1, 11):
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures(degree=deg, include_bias=False)),
        ("lr", LinearRegression()),
    ])
    pipe.fit(X_train, y_train)

    tr_pred = pipe.predict(X_train)
    te_pred = pipe.predict(X_test)

    tr_rmse = float(np.sqrt(mean_squared_error(y_train, tr_pred)))
    te_rmse = float(np.sqrt(mean_squared_error(y_test, te_pred)))
    max_abs_coef = float(np.max(np.abs(pipe.named_steps["lr"].coef_)))

    score_rows.append({
        "degree": deg,
        "train_rmse": tr_rmse,
        "test_rmse": te_rmse,
    })
    coef_rows.append({
        "degree": deg,
        "max_abs_coef": max_abs_coef,
    })

degree_scores_df = pd.DataFrame(score_rows)
degree_scores_df.to_csv(os.path.join(BASE_DIR, "degree_scores.csv"), index=False)
print(degree_scores_df.to_string(index=False))

plt.figure(figsize=(9, 5.5))
plt.plot(degree_scores_df["degree"], degree_scores_df["train_rmse"], marker="o", linewidth=2, label="Train RMSE")
plt.plot(degree_scores_df["degree"], degree_scores_df["test_rmse"], marker="s", linewidth=2, label="Test RMSE")
plt.xticks(range(1, 11))
plt.xlabel("Polynomial Degree")
plt.ylabel("RMSE (MPG)")
plt.title("Train vs. Test RMSE Across Polynomial Degrees (1 to 10)")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "degree_curve.png"), dpi=150)
plt.close()
print("\nSaved 'degree_scores.csv' and 'degree_curve.png'")


# ==============================================================================
# QUESTION 4:
# Extract the largest absolute coefficient of the fitted model for each degree
# 1 to 10, save it as 'coef_growth.csv', and draw a bar chart 'coef_growth.png'
# on a log scale. Use it to show where unregularised coefficients start to
# explode and regularisation becomes necessary.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 4: Coefficient Explosion -> 'coef_growth.csv' & 'coef_growth.png'")
print("=" * 72)

coef_growth_df = pd.DataFrame(coef_rows)
coef_growth_df.to_csv(os.path.join(BASE_DIR, "coef_growth.csv"), index=False)
print(coef_growth_df.to_string(index=False))

explosion_rows = coef_growth_df[coef_growth_df["max_abs_coef"] > 10]
explosion_deg = int(explosion_rows.iloc[0]["degree"]) if not explosion_rows.empty else int(coef_growth_df["degree"].iloc[-1])

plt.figure(figsize=(9.5, 5.5))
bars = plt.bar(
    coef_growth_df["degree"],
    coef_growth_df["max_abs_coef"],
    color=["steelblue" if d < explosion_deg else "crimson" for d in coef_growth_df["degree"]],
    edgecolor="black",
    alpha=0.85,
)
plt.yscale("log")
plt.xticks(range(1, 11))
plt.axvline(explosion_deg - 0.5, color="darkred", linestyle="--", linewidth=1.8,
            label=f"Sharp coefficient jump at Degree {explosion_deg}")
plt.xlabel("Polynomial Degree")
plt.ylabel("Largest |Coefficient| (Log Scale)")
plt.title("Unregularised Coefficient Growth Across Polynomial Degrees (Log Scale)")
plt.legend()
plt.grid(axis="y", which="both", linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "coef_growth.png"), dpi=150)
plt.close()

prev_coef = float(coef_growth_df.loc[coef_growth_df["degree"] == explosion_deg - 1, "max_abs_coef"].iloc[0])
jump_coef = float(coef_growth_df.loc[coef_growth_df["degree"] == explosion_deg, "max_abs_coef"].iloc[0])
print(
    f"\nObservation: Largest |coef_| jumps sharply at Degree {explosion_deg} "
    f"(from {prev_coef:.2f} at Degree {explosion_deg - 1} to {jump_coef:.2f}, reaching "
    f"{coef_growth_df['max_abs_coef'].iloc[-1]:.2f} at Degree 10) while test RMSE rises,\n"
    f"showing where regularisation (Ridge/Lasso) becomes necessary."
)
print("Saved 'coef_growth.csv' and 'coef_growth.png'")
