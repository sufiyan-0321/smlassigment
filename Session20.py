
# ============================================================
# FLIGHTS TIME SERIES ANALYSIS
# ============================================================

import os
import ssl
import certifi
import warnings

# SSL CERTIFICATE FIX
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

ssl_context = ssl.create_default_context(cafile=certifi.where())

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ============================================================
# QUESTION 1
# Load dataset and perform seasonal decomposition
# ============================================================

print("\n========== QUESTION 1 ==========")

# Load flights dataset
df = sns.load_dataset("flights")

print("Dataset loaded successfully!")
print(df.head())

# Create datetime column
df["date"] = pd.to_datetime(
    df["year"].astype(str) + "-" + df["month"].astype(str),
    format="%Y-%b"
)

# Create monthly passenger series
passengers = pd.Series(
    df["passengers"].values,
    index=df["date"],
    name="passengers"
)

passengers.index.name = "Date"

print("\nMonthly Passenger Series:")
print(passengers.head())

print("\nDatetimeIndex:", isinstance(passengers.index, pd.DatetimeIndex))

# Seasonal decomposition
decomposition = seasonal_decompose(
    passengers,
    model="multiplicative",
    period=12
)

observed = decomposition.observed
trend = decomposition.trend
seasonal = decomposition.seasonal
residual = decomposition.resid

# Trend 12-month percentage change
trend_pct_change = trend.pct_change(12) * 100

# Five-row figure
fig, axes = plt.subplots(
    5, 1,
    figsize=(14, 16),
    sharex=True
)

axes[0].plot(observed)
axes[0].set_title("Observed Passengers")
axes[0].set_ylabel("Passengers")

axes[1].plot(trend)
axes[1].set_title("Trend Component")
axes[1].set_ylabel("Trend")

axes[2].plot(seasonal)
axes[2].set_title("Seasonal Component")
axes[2].set_ylabel("Seasonality")

axes[3].plot(residual)
axes[3].set_title("Residual / Noise Component")
axes[3].set_ylabel("Residual")

axes[4].plot(trend_pct_change)
axes[4].set_title("Trend 12-Month Percentage Change")
axes[4].set_ylabel("Change (%)")
axes[4].set_xlabel("Date")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "flights_decomposition.png"),
    dpi=300
)

plt.show()

print("Saved: flights_decomposition.png")


# ============================================================
# QUESTION 2
# Quarterly resampling and smoothing
# ============================================================

print("\n========== QUESTION 2 ==========")

# Quarterly totals
quarterly = passengers.resample("QS").sum()

quarterly.to_csv(
    os.path.join(OUTPUT_DIR, "flights_quarterly.csv"),
    header=["passengers"]
)

print("Quarterly Passenger Totals:")
print(quarterly.head())

print("Saved: flights_quarterly.csv")

# Rolling mean
rolling_mean = passengers.rolling(window=12).mean()

# Exponential weighted moving average
ewm_mean = passengers.ewm(span=12).mean()

# Plot
plt.figure(figsize=(14, 6))

plt.plot(passengers, label="Monthly Passengers")
plt.plot(rolling_mean, label="12-Month Rolling Mean")
plt.plot(ewm_mean, label="EWMA (Span=12)")

plt.title("Flights Passenger Time Series Smoothing")
plt.xlabel("Date")
plt.ylabel("Number of Passengers")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "flights_smoothing.png"),
    dpi=300
)

plt.show()

print("Saved: flights_smoothing.png")


# ============================================================
# QUESTION 3
# Augmented Dickey-Fuller Test
# ============================================================

print("\n========== QUESTION 3 ==========")

log_series = np.log(passengers)

log_diff = log_series.diff().dropna()

log_diff_seasonal = (
    log_series.diff().diff(12).dropna()
)


def run_adf(series, series_name):

    result = adfuller(series.dropna())

    return {
        "Series": series_name,
        "ADF_Statistic": result[0],
        "P_Value": result[1],
        "Stationary": result[1] < 0.05
    }


adf_results = []

adf_results.append(
    run_adf(passengers, "Raw Series")
)

adf_results.append(
    run_adf(log_series, "Log Series")
)

adf_results.append(
    run_adf(log_diff, "Log First Difference")
)

adf_results.append(
    run_adf(
        log_diff_seasonal,
        "Log First + Seasonal Difference"
    )
)

adf_df = pd.DataFrame(adf_results)

adf_df.to_csv(
    os.path.join(OUTPUT_DIR, "adf_results.csv"),
    index=False
)

print("\nADF Test Results:")
print(adf_df.round(4).to_string(index=False))

print("Saved: adf_results.csv")

# First stationary version
stationary_rows = adf_df[adf_df["Stationary"] == True]

if not stationary_rows.empty:

    first_stationary = stationary_rows.iloc[0]["Series"]

    print("\nFirst Stationary Version:")
    print(first_stationary)

else:

    print("\nNo tested version was stationary at p < 0.05.")


# ============================================================
# QUESTION 4
# AR(2), MA(2), ARMA(1,1), ARIMA(1,1,1)
# ============================================================

print("\n========== QUESTION 4 ==========")

# First 120 months for training
train = passengers.iloc[:120]

# Remaining 24 months for testing
test = passengers.iloc[120:]

# Log transformation
log_train = np.log(train)

# Log first difference
log_diff_train = log_train.diff().dropna()

actual_passengers = test.values

last_log = log_train.iloc[-1]

model_results = []


# ------------------------------------------------------------
# MODEL 1: AR(2)
# ------------------------------------------------------------

ar_model = ARIMA(
    log_diff_train,
    order=(2, 0, 0)
)

ar_fit = ar_model.fit()

ar_forecast = ar_fit.forecast(steps=24)

ar_level_forecast = np.exp(
    last_log + np.cumsum(ar_forecast)
)

ar_rmse = np.sqrt(
    mean_squared_error(
        actual_passengers,
        ar_level_forecast
    )
)

model_results.append({
    "Model": "AR(2)",
    "Test_RMSE": ar_rmse
})


# ------------------------------------------------------------
# MODEL 2: MA(2)
# ------------------------------------------------------------

ma_model = ARIMA(
    log_diff_train,
    order=(0, 0, 2)
)

ma_fit = ma_model.fit()

ma_forecast = ma_fit.forecast(steps=24)

ma_level_forecast = np.exp(
    last_log + np.cumsum(ma_forecast)
)

ma_rmse = np.sqrt(
    mean_squared_error(
        actual_passengers,
        ma_level_forecast
    )
)

model_results.append({
    "Model": "MA(2)",
    "Test_RMSE": ma_rmse
})


# ------------------------------------------------------------
# MODEL 3: ARMA(1,1)
# ------------------------------------------------------------

arma_model = ARIMA(
    log_diff_train,
    order=(1, 0, 1)
)

arma_fit = arma_model.fit()

arma_forecast = arma_fit.forecast(steps=24)

arma_level_forecast = np.exp(
    last_log + np.cumsum(arma_forecast)
)

arma_rmse = np.sqrt(
    mean_squared_error(
        actual_passengers,
        arma_level_forecast
    )
)

model_results.append({
    "Model": "ARMA(1,1)",
    "Test_RMSE": arma_rmse
})


# ------------------------------------------------------------
# MODEL 4: ARIMA(1,1,1) ON LOG SERIES
# ------------------------------------------------------------

arima_model = ARIMA(
    log_train,
    order=(1, 1, 1)
)

arima_fit = arima_model.fit()

arima_log_forecast = arima_fit.forecast(steps=24)

arima_level_forecast = np.exp(arima_log_forecast)

arima_rmse = np.sqrt(
    mean_squared_error(
        actual_passengers,
        arima_level_forecast
    )
)

model_results.append({
    "Model": "ARIMA(1,1,1)",
    "Test_RMSE": arima_rmse
})


# ------------------------------------------------------------
# COMPARE MODELS
# ------------------------------------------------------------

arima_compare = pd.DataFrame(model_results)

arima_compare = arima_compare.sort_values(
    by="Test_RMSE"
)

arima_compare.to_csv(
    os.path.join(OUTPUT_DIR, "arima_compare.csv"),
    index=False
)

print("\nARIMA Model Comparison:")
print(arima_compare.round(4).to_string(index=False))

print("\nBest Model:")
print(arima_compare.iloc[0]["Model"])

print("Lowest Test RMSE:")
print(round(arima_compare.iloc[0]["Test_RMSE"], 4))

print("Saved: arima_compare.csv")


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n========== ALL QUESTIONS COMPLETED ==========")

print("1. flights_decomposition.png")
print("2. flights_quarterly.csv")
print("3. flights_smoothing.png")
print("4. adf_results.csv")
print("5. arima_compare.csv")
