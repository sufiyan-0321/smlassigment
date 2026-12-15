
# ============================================================
# NBFC LOAN CASE STUDY
# Complete Solution: Question 1 to Question 4
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import warnings

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.pipeline import Pipeline as SklearnPipeline
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

# Reproducibility
np.random.seed(42)


# ============================================================
# QUESTION 1: GENERATE 5000 NBFC APPLICANTS
# ============================================================

n = 5000

age = np.random.randint(21, 61, n)

monthly_income = np.random.randint(15000, 150001, n)

loan_amount = np.random.randint(50000, 1500001, n)

tenure_months = np.random.choice(
    [6, 12, 18, 24, 36, 48, 60],
    n
)

employment_type = np.random.choice(
    ["Salaried", "Self-employed", "Gig"],
    n,
    p=[0.55, 0.30, 0.15]
)

city_tier = np.random.choice([1, 2, 3], n)

existing_emis = np.random.randint(0, 5, n)

credit_score = np.random.randint(300, 901, n).astype(float)


# Add 8% missing values in credit_score
missing_indices = np.random.choice(
    n,
    size=int(n * 0.08),
    replace=False
)

credit_score[missing_indices] = np.nan


# Add 50 extreme income values
extreme_indices = np.random.choice(
    n,
    size=50,
    replace=False
)

monthly_income[extreme_indices] *= np.random.randint(8, 20, 50)


# Generate defaulted target with approximately 10% defaults
income_for_risk = np.maximum(monthly_income, 1)

credit_for_risk = np.where(
    np.isnan(credit_score),
    600,
    credit_score
)

risk_score = (
    (loan_amount / income_for_risk) * 0.35
    + existing_emis * 0.12
    + (700 - credit_for_risk) / 400 * 0.25
    + (employment_type == "Gig") * 0.15
    + (employment_type == "Self-employed") * 0.08
    + (age < 25) * 0.08
)

# Convert risk score into default probability
risk_scaled = (
    (risk_score - risk_score.min())
    / (risk_score.max() - risk_score.min())
)

default_probability = 0.02 + 0.16 * risk_scaled

defaulted = (
    np.random.random(n) < default_probability
).astype(int)


# Create DataFrame
df = pd.DataFrame({
    "age": age,
    "monthly_income_inr": monthly_income,
    "loan_amount_inr": loan_amount,
    "tenure_months": tenure_months,
    "employment_type": employment_type,
    "city_tier": city_tier,
    "existing_emis": existing_emis,
    "credit_score": credit_score,
    "defaulted": defaulted
})


# Print dataset information
print("\n========== QUESTION 1 ==========")

print("\nDataset Shape:")
print(df.shape)

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDefault Rate:")
print(round(df["defaulted"].mean() * 100, 2), "%")


# Save raw dataset
df.to_csv("nbfc_loans_raw.csv", index=False)

print("\nnbfc_loans_raw.csv saved successfully!")


# ============================================================
# QUESTION 2: PREPROCESSING AND TRAIN-TEST SPLIT
# ============================================================

print("\n========== QUESTION 2 ==========")

X = df.drop("defaulted", axis=1)
y = df["defaulted"]


# Split 80/20 with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)


# Fill credit_score using TRAINING median only
credit_median = X_train["credit_score"].median()

X_train = X_train.copy()
X_test = X_test.copy()

X_train["credit_score"] = X_train["credit_score"].fillna(
    credit_median
)

X_test["credit_score"] = X_test["credit_score"].fillna(
    credit_median
)


# Cap monthly income using TRAINING IQR fences only
Q1 = X_train["monthly_income_inr"].quantile(0.25)
Q3 = X_train["monthly_income_inr"].quantile(0.75)

IQR = Q3 - Q1

lower_fence = Q1 - 1.5 * IQR
upper_fence = Q3 + 1.5 * IQR

X_train["monthly_income_inr"] = X_train[
    "monthly_income_inr"
].clip(lower=lower_fence, upper=upper_fence)

X_test["monthly_income_inr"] = X_test[
    "monthly_income_inr"
].clip(lower=lower_fence, upper=upper_fence)


# Define columns
numeric_features = [
    "age",
    "monthly_income_inr",
    "loan_amount_inr",
    "tenure_months",
    "city_tier",
    "existing_emis",
    "credit_score"
]

categorical_features = [
    "employment_type"
]


# ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numeric",
            StandardScaler(),
            numeric_features
        )
    ]
)


# Fit only on training data
X_train_prepared = preprocessor.fit_transform(X_train)

X_test_prepared = preprocessor.transform(X_test)


# Convert sparse arrays if necessary
if hasattr(X_train_prepared, "toarray"):
    X_train_prepared = X_train_prepared.toarray()

if hasattr(X_test_prepared, "toarray"):
    X_test_prepared = X_test_prepared.toarray()


# Save four arrays
np.savez(
    "nbfc_train_test.npz",
    X_train=X_train_prepared,
    X_test=X_test_prepared,
    y_train=y_train.to_numpy(),
    y_test=y_test.to_numpy()
)

print("Training data shape:", X_train_prepared.shape)
print("Testing data shape:", X_test_prepared.shape)

print("\nnbfc_train_test.npz saved successfully!")


# ============================================================
# QUESTION 3: LOGISTIC REGRESSION AND RANDOM FOREST
# ============================================================

print("\n========== QUESTION 3 ==========")


# Logistic Regression
log_model = LogisticRegression(max_iter=1000)

log_model.fit(X_train_prepared, y_train)

log_predictions = log_model.predict_proba(
    X_test_prepared
)[:, 1]

log_auc = roc_auc_score(y_test, log_predictions)


# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf_model.fit(X_train_prepared, y_train)

rf_predictions = rf_model.predict_proba(
    X_test_prepared
)[:, 1]

rf_auc = roc_auc_score(y_test, rf_predictions)


print("Logistic Regression ROC-AUC:", round(log_auc, 4))
print("Random Forest ROC-AUC:", round(rf_auc, 4))


# Plot ROC curves
fpr_log, tpr_log, _ = roc_curve(y_test, log_predictions)

fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_predictions)

plt.figure(figsize=(9, 6))

plt.plot(
    fpr_log,
    tpr_log,
    label=f"Logistic Regression (AUC = {log_auc:.3f})"
)

plt.plot(
    fpr_rf,
    tpr_rf,
    label=f"Random Forest (AUC = {rf_auc:.3f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("NBFC Loan Default - ROC Curves")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("nbfc_roc.png", dpi=300)

plt.show()


# Get feature names
feature_names = preprocessor.get_feature_names_out()

# Get Random Forest feature importances
importances = rf_model.feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})

# Top 5 risk factors
top_5 = importance_df.sort_values(
    by="importance",
    ascending=False
).head(5)

top_5.to_csv(
    "top_risk_factors.csv",
    index=False
)

print("\nTop 5 Risk Factors:")
print(top_5)

print("\nnbfc_roc.png and top_risk_factors.csv saved!")


# ============================================================
# QUESTION 4: SMOTE + GRID SEARCH CV + FINAL MODEL
# ============================================================

print("\n========== QUESTION 4 ==========")


# Build imbalanced-learn Pipeline
smote_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=42)),
        (
            "classifier",
            RandomForestClassifier(random_state=42)
        )
    ]
)


# Parameter grid
param_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [6, 10]
}


# Stratified 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# GridSearchCV
grid_search = GridSearchCV(
    estimator=smote_pipeline,
    param_grid=param_grid,
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1,
    verbose=1
)


# Fit on training DataFrame
grid_search.fit(X_train, y_train)


print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross Validation ROC-AUC:")
print(round(grid_search.best_score_, 4))


# Evaluate tuned model on test data
smote_model = grid_search.best_estimator_

smote_predictions = smote_model.predict_proba(
    X_test
)[:, 1]

smote_auc = roc_auc_score(
    y_test,
    smote_predictions
)


print("\n========== MODEL COMPARISON ==========")

comparison = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest",
        "SMOTE + Tuned Random Forest"
    ],
    "Test ROC-AUC": [
        log_auc,
        rf_auc,
        smote_auc
    ]
})

print(comparison.to_string(index=False))


# Save best overall model
best_model_name = comparison.loc[
    comparison["Test ROC-AUC"].idxmax(),
    "Model"
]

if best_model_name == "Logistic Regression":

    final_model = SklearnPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", log_model)
        ]
    )

elif best_model_name == "Random Forest":

    final_model = SklearnPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", rf_model)
        ]
    )

else:

    final_model = smote_model


joblib.dump(
    final_model,
    "nbfc_final_model.joblib"
)

print("\nBest Overall Model:", best_model_name)

print("\nnbfc_final_model.joblib saved successfully!")

print("\n========== ALL QUESTIONS COMPLETED ==========")
