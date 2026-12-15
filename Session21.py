
# ============================================================
# KIRANA STORE SALES FORECASTING
# Notebook: kirana_forecast.ipynb
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

OUTPUT_DIR = os.getcwd()


# ============================================================
# QUESTION 1
# Generate 731 daily sales values and create features
# ============================================================

print("\n========== QUESTION 1 ==========")

# Reproducibility
np.random.seed(42)

# Generate dates: 1 January 2023, 731 days
dates = pd.date_range(
    start="2023-01-01",
    periods=731,
    freq="D"
)

# Generate sales
base_sales = 12000

weekend_effect = np.where(
    dates.dayofweek >= 5,
    0.25,
    0
)

# Last 7 days of October each year
october_effect = np.where(
    (dates.month == 10) & (dates.day >= 25),
    0.40,
    0
)

# Random noise
noise = np.random.normal(
    loc=0,
    scale=800,
    size=731
)

sales = (
    base_sales
    * (1 + weekend_effect)
    * (1 + october_effect)
    + noise
)

# Create DataFrame
df = pd.DataFrame({
    "date": dates,
    "sales": sales
})

df.set_index("date", inplace=True)

# Create lag features
df["lag_1"] = df["sales"].shift(1)
df["lag_7"] = df["sales"].shift(7)
df["lag_14"] = df["sales"].shift(14)

# Shifted rolling mean and standard deviation
df["rolling_mean_7"] = (
    df["sales"]
    .shift(1)
    .rolling(window=7)
    .mean()
)

df["rolling_std_7"] = (
    df["sales"]
    .shift(1)
    .rolling(window=7)
    .std()
)

# Calendar features
df["day_of_week"] = df.index.dayofweek
df["month"] = df.index.month

df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)

# Save features
df.to_csv(
    os.path.join(OUTPUT_DIR, "kirana_features.csv")
)

print("Dataset generated successfully!")
print("\nFirst five rows:")
print(df.head())

print("\nDataset shape:", df.shape)

print("\nSaved: kirana_features.csv")


# ============================================================
# QUESTION 2
# Drop missing values
# Chronological split
# Random Forest and Seasonal Naive
# ============================================================

print("\n========== QUESTION 2 ==========")

# Drop missing values
data = df.dropna().copy()

# Feature columns
feature_columns = [
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_std_7",
    "day_of_week",
    "month",
    "is_weekend"
]

X = data[feature_columns]
y = data["sales"]

# Last 90 days as test set
X_train = X.iloc[:-90]
X_test = X.iloc[-90:]

y_train = y.iloc[:-90]
y_test = y.iloc[-90:]

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# Random Forest Regressor
rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

print("\nRandom Forest training completed!")

# Seasonal naive baseline
naive_predictions = X_test["lag_7"].values

print("Seasonal Naive predictions generated!")

# Create prediction DataFrame
predictions_df = pd.DataFrame({
    "date": X_test.index,
    "actual_sales": y_test.values,
    "rf_predictions": rf_predictions,
    "seasonal_naive_predictions": naive_predictions
})

predictions_df.to_csv(
    os.path.join(OUTPUT_DIR, "rf_predictions.csv"),
    index=False
)

print("\nSaved: rf_predictions.csv")


# ============================================================
# QUESTION 3
# XGBoost Regressor
# Add predictions to existing CSV
# Plot actual vs three forecasts
# ============================================================

print("\n========== QUESTION 3 ==========")

xgb_model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    random_state=42,
    objective="reg:squarederror",
    n_jobs=-1
)

xgb_model.fit(X_train, y_train)

xgb_predictions = xgb_model.predict(X_test)

print("XGBoost training completed!")

# Add XGBoost predictions
predictions_df["xgb_predictions"] = xgb_predictions

# Save updated predictions
predictions_df.to_csv(
    os.path.join(OUTPUT_DIR, "rf_predictions.csv"),
    index=False
)

print("XGBoost predictions added!")
print("Updated: rf_predictions.csv")

# Plot actual and forecast values
plt.figure(figsize=(15, 7))

plt.plot(
    predictions_df["date"],
    predictions_df["actual_sales"],
    label="Actual Sales"
)

plt.plot(
    predictions_df["date"],
    predictions_df["rf_predictions"],
    label="Random Forest"
)

plt.plot(
    predictions_df["date"],
    predictions_df["seasonal_naive_predictions"],
    label="Seasonal Naive"
)

plt.plot(
    predictions_df["date"],
    predictions_df["xgb_predictions"],
    label="XGBoost"
)

plt.title("Kirana Store - 90 Days Sales Forecast")
plt.xlabel("Date")
plt.ylabel("Sales (Rupees)")

plt.legend()
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "kirana_forecast.png"),
    dpi=300
)

plt.show()

print("Saved: kirana_forecast.png")


# ============================================================
# QUESTION 4
# Custom NumPy metrics: MAE, RMSE, MAPE, SMAPE
# ============================================================

print("\n========== QUESTION 4 ==========")


# MAE function
def calculate_mae(actual, forecast):

    actual = np.array(actual)
    forecast = np.array(forecast)

    return np.mean(np.abs(actual - forecast))


# RMSE function
def calculate_rmse(actual, forecast):

    actual = np.array(actual)
    forecast = np.array(forecast)

    return np.sqrt(
        np.mean((actual - forecast) ** 2)
    )


# MAPE function
def calculate_mape(actual, forecast):

    actual = np.array(actual)
    forecast = np.array(forecast)

    nonzero = actual != 0

    return np.mean(
        np.abs(
            (actual[nonzero] - forecast[nonzero])
            / actual[nonzero]
        )
    ) * 100


# SMAPE function
def calculate_smape(actual, forecast):

    actual = np.array(actual)
    forecast = np.array(forecast)

    denominator = (
        np.abs(actual) + np.abs(forecast)
    )

    values = np.divide(
        2 * np.abs(actual - forecast),
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0
    )

    return np.mean(values) * 100


# Compare all three forecasts
forecast_models = {
    "Random Forest": predictions_df["rf_predictions"],
    "Seasonal Naive": predictions_df["seasonal_naive_predictions"],
    "XGBoost": predictions_df["xgb_predictions"]
}

metrics_results = []

actual = predictions_df["actual_sales"].values

for model_name, forecast in forecast_models.items():

    forecast = np.array(forecast)

    metrics_results.append({
        "Model": model_name,
        "MAE": calculate_mae(actual, forecast),
        "RMSE": calculate_rmse(actual, forecast),
        "MAPE": calculate_mape(actual, forecast),
        "SMAPE": calculate_smape(actual, forecast)
    })


# Create metrics DataFrame
metrics_df = pd.DataFrame(metrics_results)

metrics_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "kirana_forecast_metrics.csv"
    ),
    index=False
)

print("\nForecast Evaluation Metrics:")
print(metrics_df.round(4).to_string(index=False))

print("\nSaved: kirana_forecast_metrics.csv")


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n========== ALL TASKS COMPLETED ==========")

print("1. kirana_features.csv")
print("2. rf_predictions.csv")
print("3. kirana_forecast.png")
print("4. kirana_forecast_metrics.csv")

print("\nBest model based on RMSE:")

best_model = metrics_df.loc[
    metrics_df["RMSE"].idxmin(),
    "Model"
]

print(best_model)
