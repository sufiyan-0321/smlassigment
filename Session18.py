
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline

# Load dataset
df = sns.load_dataset("mpg")

# Drop missing rows
df = df.dropna()

# Select features and target
feature_columns = ["horsepower", "weight", "displacement", "acceleration"]
X = df[feature_columns]
y = df["mpg"]

# Split data: 75% training, 25% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Create polynomial features of degree 3
poly = PolynomialFeatures(degree=3, include_bias=False)

X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# Scale features: fit only on training data
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_poly)
X_test_scaled = scaler.transform(X_test_poly)

print("Original features:", X_train.shape[1])
print("Polynomial features:", X_train_scaled.shape[1])
print("Training rows:", X_train_scaled.shape[0])
print("Testing rows:", X_test_scaled.shape[0])

#1.<p>Generate 4,000 subscribers of a fictional mobile recharge service in a notebook named 'recharge_cv.ipynb', with user_id, tenure_months 
# (1 to 60), monthly_recharge_inr (99 to 999), data_gb_used (0 to 60), complaints_last_90d (0 to 6), plan_type (Prepaid_Basic, Prepaid_Plus or 
# Postpaid) and churned. Make churn about 15%, more likely with complaints and short tenure, using `np.random.seed(42)`. Save as 'recharge_churn.csv'.</p>


# Train unregularised Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)

# Predictions
lr_train_pred = lr_model.predict(X_train_scaled)
lr_test_pred = lr_model.predict(X_test_scaled)

# Calculate RMSE
lr_train_rmse = np.sqrt(mean_squared_error(y_train, lr_train_pred))
lr_test_rmse = np.sqrt(mean_squared_error(y_test, lr_test_pred))

print("Linear Regression Results")
print("-------------------------")
print("Train RMSE:", round(lr_train_rmse, 4))
print("Test RMSE:", round(lr_test_rmse, 4))


#2. <p>One-hot encode plan_type, then split 25% off with `random_state` set to 0, 1, 2, 3 and 4 in turn, and train `RandomForestClassifier(n_estimators=100, 
# random_state=42)` each time. Save 'holdout_f1.csv' with the test F1 of each run plus the minimum, maximum and standard deviation.</p>


models = {
    "LinearRegression": lr_model,
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.1, max_iter=10000),
    "ElasticNet": ElasticNet(
        alpha=0.1,
        l1_ratio=0.5,
        max_iter=10000
    )
}

comparison_results = []

for name, model in models.items():

    # Fit model
    if name != "LinearRegression":
        model.fit(X_train_scaled, y_train)

    # Predictions
    train_pred = model.predict(X_train_scaled)
    test_pred = model.predict(X_test_scaled)

    # RMSE
    train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))

    # Count coefficients exactly equal to zero
    zero_coefficients = np.sum(model.coef_ == 0)

    comparison_results.append({
        "Model": name,
        "Train_RMSE": train_rmse,
        "Test_RMSE": test_rmse,
        "Zero_Coefficients": zero_coefficients
    })

    print(
        name,
        "| Train RMSE:", round(train_rmse, 4),
        "| Test RMSE:", round(test_rmse, 4),
        "| Zero coefficients:", zero_coefficients
    )

# Save comparison CSV
comparison_df = pd.DataFrame(comparison_results)
comparison_df.to_csv("regularization_compare.csv", index=False)

print("\nSaved: regularization_compare.csv")


#3. <p>Sort the rows by plan_type, then compare `KFold(n_splits=5)` with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` 
# using `cross_val_score(scoring='f1')` on the random forest. Save 'kfold_vs_stratified.csv' with each fold's churn rate and F1, and 
# the mean and standard deviation for both splitters.</p>


plt.figure(figsize=(10, 6))

for name, model in models.items():

    # Absolute coefficient values
    coefficients = np.abs(model.coef_)

    # Sort coefficients
    sorted_coefficients = np.sort(coefficients)

    # Add small constant to avoid zeros
    sorted_coefficients = sorted_coefficients + 1e-6

    plt.plot(
        range(1, len(sorted_coefficients) + 1),
        sorted_coefficients,
        marker="o",
        markersize=3,
        label=name
    )

plt.yscale("log")
plt.xlabel("Coefficient Rank")
plt.ylabel("Absolute Coefficient (Log Scale)")
plt.title("Coefficient Shrinkage Comparison")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("coef_shrinkage.png", dpi=300)
plt.show()

print("Saved: coef_shrinkage.png")


#4. <p>Run `cross_val_score` with a stratified splitter for 3, 5 and 10 folds, and save 'best_fold_choice.csv' with mean F1, 
# standard deviation and run time for each. Add a column marking the fold count you choose, the one with the lowest standard 
# deviation that finishes in under 2 minutes.</p>


alphas = np.logspace(-3, 1, 20)

lasso_results = []
lasso_models = []

for alpha in alphas:

    lasso_model = Lasso(
        alpha=alpha,
        max_iter=50000
    )

    lasso_model.fit(X_train_scaled, y_train)

    # Predictions
    train_pred = lasso_model.predict(X_train_scaled)
    test_pred = lasso_model.predict(X_test_scaled)

    # RMSE
    train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))

    # Count non-zero coefficients
    nonzero_count = np.sum(lasso_model.coef_ != 0)

    lasso_results.append({
        "Alpha": alpha,
        "Non_Zero_Coefficients": nonzero_count,
        "Train_RMSE": train_rmse,
        "Test_RMSE": test_rmse
    })

    lasso_models.append(lasso_model)

# Create results DataFrame
lasso_df = pd.DataFrame(lasso_results)

# Select alpha with lowest test RMSE
best_index = lasso_df["Test_RMSE"].idxmin()
best_alpha = lasso_df.loc[best_index, "Alpha"]
best_test_rmse = lasso_df.loc[best_index, "Test_RMSE"]

print("Best Alpha:", best_alpha)
print("Lowest Test RMSE:", best_test_rmse)
print(
    "Non-zero coefficients:",
    lasso_df.loc[best_index, "Non_Zero_Coefficients"]
)

# Save the best model as a complete pipeline
best_lasso_pipeline = Pipeline([
    ("polynomial", PolynomialFeatures(degree=3, include_bias=False)),
    ("scaler", StandardScaler()),
    ("lasso", Lasso(alpha=best_alpha, max_iter=50000))
])

best_lasso_pipeline.fit(X_train, y_train)

joblib.dump(best_lasso_pipeline, "mpg_lasso.joblib")

print("Saved: mpg_lasso.joblib")


fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# First plot: Non-zero coefficients vs alpha
axes[0].plot(
    lasso_df["Alpha"],
    lasso_df["Non_Zero_Coefficients"],
    marker="o"
)
axes[0].set_xscale("log")
axes[0].set_xlabel("Alpha")
axes[0].set_ylabel("Number of Non-Zero Coefficients")
axes[0].set_title("Lasso: Non-Zero Coefficients vs Alpha")
axes[0].grid(True, alpha=0.3)

# Second plot: Test RMSE vs alpha
axes[1].plot(
    lasso_df["Alpha"],
    lasso_df["Test_RMSE"],
    marker="o"
)
axes[1].set_xscale("log")
axes[1].set_xlabel("Alpha")
axes[1].set_ylabel("Test RMSE")
axes[1].set_title("Lasso: Test RMSE vs Alpha")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("lasso_alpha_sweep.png", dpi=300)
plt.show()

print("Saved: lasso_alpha_sweep.png")
