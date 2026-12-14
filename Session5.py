"""
Session5.py — Complete Assignment Solutions (Questions 1 to 4)
Simple Linear Regression & Cost Function (Housing Society Electricity Units)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# QUESTION 2:
# Generate 300 flats for a fictional housing society in a notebook named
# 'society_regression.ipynb', with flat_area_sqft (500 to 1800),
# carpet_area_sqft (75% to 90% of flat_area_sqft), occupants (1 to 6),
# ac_count (0 to 3) and monthly_units = 40 + 0.12 x flat_area_sqft +
# 14 x occupants + 18 x ac_count + noise from N(0, 25), using np.random.seed(42).
# Save it as 'society_units.csv'.
# ==============================================================================
print("=" * 70)
print("QUESTION 2: Generate 300 Flats -> 'society_units.csv'")
print("=" * 70)

np.random.seed(42)

n_flats = 300
flat_area_sqft = np.round(np.random.uniform(500, 1800, size=n_flats), 1)
carpet_ratio = np.random.uniform(0.75, 0.90, size=n_flats)
carpet_area_sqft = np.round(flat_area_sqft * carpet_ratio, 1)
occupants = np.random.randint(1, 7, size=n_flats)
ac_count = np.random.randint(0, 4, size=n_flats)
noise = np.random.normal(0, 25, size=n_flats)

monthly_units = np.round(
    40 + 0.12 * flat_area_sqft + 14 * occupants + 18 * ac_count + noise,
    2,
)

df = pd.DataFrame({
    "flat_area_sqft": flat_area_sqft,
    "carpet_area_sqft": carpet_area_sqft,
    "occupants": occupants,
    "ac_count": ac_count,
    "monthly_units": monthly_units,
})

csv_path = os.path.join(BASE_DIR, "society_units.csv")
df.to_csv(csv_path, index=False)
print(f"Saved {len(df)} flats to 'society_units.csv'")
print(df.head().to_string(index=False))


# ==============================================================================
# QUESTION 3:
# Fit a simple LinearRegression of monthly_units on flat_area_sqft only, and
# print the slope m and intercept c from coef_ and intercept_. Print the
# Pearson correlation of the two columns as your linearity check, then predict
# the units for a 1,200 sqft flat both with predict() and by hand with
# y = mx + c.
# ==============================================================================
print("\n" + "=" * 70)
print("QUESTION 3: Simple LinearRegression, Correlation & 1,200 sqft Prediction")
print("=" * 70)

X = df[["flat_area_sqft"]]
y = df["monthly_units"]

model = LinearRegression()
model.fit(X, y)

m = float(model.coef_[0])
c = float(model.intercept_)
pearson_r = float(df["flat_area_sqft"].corr(df["monthly_units"]))

pred_model = float(model.predict(pd.DataFrame({"flat_area_sqft": [1200.0]}))[0])
pred_hand = m * 1200.0 + c

print(f"Slope (m) from coef_          : {m:.6f}")
print(f"Intercept (c) from intercept_ : {c:.6f}")
print(f"Pearson correlation (r)       : {pearson_r:.6f}")
print(f"Prediction for 1,200 sqft via predict() : {pred_model:.6f} units")
print(f"Prediction for 1,200 sqft by hand (mx+c): {pred_hand:.6f} units")


# ==============================================================================
# QUESTION 4:
# Plot a scatter of flat_area_sqft against monthly_units with the fitted
# regression line, a title, axis labels in units, and the equation y = mx + c
# written on the chart. Save it as 'area_vs_units.png'. Hint: draw the line
# from np.linspace points passed through predict().
# ==============================================================================
print("\n" + "=" * 70)
print("QUESTION 4: Scatter + Regression Line -> 'area_vs_units.png'")
print("=" * 70)

x_line = np.linspace(df["flat_area_sqft"].min(), df["flat_area_sqft"].max(), 100)
y_line = model.predict(pd.DataFrame({"flat_area_sqft": x_line}))

plt.figure(figsize=(9, 5.5))
plt.scatter(df["flat_area_sqft"], df["monthly_units"], alpha=0.65, edgecolors="white", label="Flats (n=300)")
plt.plot(x_line, y_line, color="crimson", linewidth=2.5, label="Fitted Regression Line")

sign = "+" if c >= 0 else "-"
eq_text = f"y = {m:.4f}x {sign} {abs(c):.2f}"
plt.text(
    0.05,
    0.92,
    eq_text,
    transform=plt.gca().transAxes,
    fontsize=12,
    fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", edgecolor="crimson", alpha=0.9),
)

plt.title("Flat Area vs. Monthly Electricity Consumption (Greenfield Residency)")
plt.xlabel("Flat Area (sq ft)")
plt.ylabel("Monthly Electricity Consumption (Units / kWh)")
plt.legend(loc="lower right")
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()

area_fig_path = os.path.join(BASE_DIR, "area_vs_units.png")
plt.savefig(area_fig_path, dpi=150)
plt.close()
print(f"Equation plotted: {eq_text}")
print("Saved chart to 'area_vs_units.png'")


# ==============================================================================
# QUESTION 1:
# Compute the cost function by hand as the mean of squared errors with NumPy
# for slopes from 0.04 to 0.20 in steps of 0.01, keeping the intercept fixed
# at the fitted value. Plot cost against slope in 'cost_curve.png', mark the
# lowest point, and print how close it is to the slope LinearRegression found.
# ==============================================================================
print("\n" + "=" * 70)
print("QUESTION 1: Manual MSE Cost Curve & Comparison -> 'cost_curve.png'")
print("=" * 70)

x_arr = df["flat_area_sqft"].to_numpy()
y_arr = df["monthly_units"].to_numpy()

slopes = np.round(np.arange(0.04, 0.201, 0.01), 2)
costs = np.array([np.mean((y_arr - (s * x_arr + c)) ** 2) for s in slopes])

min_idx = int(np.argmin(costs))
best_grid_slope = float(slopes[min_idx])
min_cost = float(costs[min_idx])
diff_slope = abs(best_grid_slope - m)

for s, mse in zip(slopes, costs):
    print(f"  slope = {s:.2f} -> MSE cost = {mse:.2f}")

plt.figure(figsize=(9, 5.5))
plt.plot(slopes, costs, marker="o", linewidth=2, color="navy", label="MSE Cost J(m)")
plt.scatter([best_grid_slope], [min_cost], color="red", s=120, zorder=5, label=f"Lowest Point (m={best_grid_slope:.2f}, MSE={min_cost:.2f})")
plt.axvline(m, color="green", linestyle="--", linewidth=1.8, label=f"LinearRegression Slope (m={m:.4f})")

plt.title("MSE Cost Function vs. Slope (Intercept Fixed at Fitted c)")
plt.xlabel("Slope (m)")
plt.ylabel("Mean Squared Error (MSE)")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()

cost_fig_path = os.path.join(BASE_DIR, "cost_curve.png")
plt.savefig(cost_fig_path, dpi=150)
plt.close()

print(f"\nLowest grid-search slope : {best_grid_slope:.2f} (MSE = {min_cost:.4f})")
print(f"LinearRegression slope   : {m:.6f}")
print(f"Absolute difference      : {diff_slope:.6f}")
print("Saved chart to 'cost_curve.png'")
