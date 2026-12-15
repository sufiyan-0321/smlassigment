
import os
import time
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    GridSearchCV,
    StratifiedKFold,
    cross_val_score
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score
)

from imblearn.over_sampling import SMOTE


# =====================================================
# STEP 1: SET FILE LOCATION
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

csv_path = os.path.join(BASE_DIR, "recharge_churn.csv")


# =====================================================
# STEP 2: GENERATE DATASET IF CSV IS MISSING
# =====================================================

if not os.path.exists(csv_path):

    print("CSV not found. Generating dataset...")

    np.random.seed(42)

    n = 4000

    df = pd.DataFrame({
        "user_id": np.arange(1, n + 1),

        "tenure_months": np.random.randint(1, 61, n),

        "monthly_recharge_inr": np.random.randint(99, 1000, n),

        "data_gb_used": np.random.randint(0, 61, n),

        "complaints_last_90d": np.random.randint(0, 7, n),

        "plan_type": np.random.choice(
            ["Prepaid_Basic", "Prepaid_Plus", "Postpaid"],
            n
        )
    })

    logit = (
        -2.3
        + 0.45 * df["complaints_last_90d"]
        - 0.025 * df["tenure_months"]
    )

    probability = 1 / (1 + np.exp(-logit))

    df["churned"] = np.random.binomial(
        1,
        probability,
        n
    )

    df.to_csv(csv_path, index=False)

    print("Dataset generated successfully!")

else:
    print("Existing CSV found!")


# Load dataset
df = pd.read_csv(csv_path)

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)
print("Churn percentage:", round(df["churned"].mean() * 100, 2), "%")


# =====================================================
# STEP 3: ONE-HOT ENCODING AND TRAIN TEST SPLIT
# =====================================================

X = pd.get_dummies(
    df.drop(columns=["user_id", "churned"]),
    columns=["plan_type"],
    dtype=int
)

y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=42
)

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Features:", X.shape[1])


# =====================================================
# QUESTION 1: RANDOMIZED SEARCH CV
# =====================================================

print("\n========== QUESTION 1 ==========")

rf = RandomForestClassifier(
    random_state=42,
    n_jobs=-1
)

param_dist = {
    "n_estimators": [100, 200, 300],
    "max_depth": [4, 6, 8, None],
    "min_samples_leaf": [1, 3, 5]
}

random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_dist,
    n_iter=10,
    cv=3,
    scoring="f1",
    random_state=42,
    n_jobs=-1,
    refit=True
)

random_search.fit(X_train, y_train)

best_rf = random_search.best_estimator_

print("Best Random Forest Parameters:")
print(random_search.best_params_)

print("Best Random Forest CV F1:")
print(round(random_search.best_score_, 4))


# =====================================================
# QUESTION 2: SVM GRID SEARCH CV
# =====================================================

print("\n========== QUESTION 2 ==========")

svm_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svc", SVC(random_state=42))
])

svm_param_grid = {
    "svc__C": [0.5, 1, 5],
    "svc__gamma": ["scale", 0.05]
}

svm_grid = GridSearchCV(
    estimator=svm_pipeline,
    param_grid=svm_param_grid,
    cv=3,
    scoring="f1",
    n_jobs=-1,
    refit=True
)

svm_grid.fit(X_train, y_train)

best_svm = svm_grid.best_estimator_

print("Best SVM Parameters:")
print(svm_grid.best_params_)

print("Best SVM CV F1:")
print(round(svm_grid.best_score_, 4))

svm_results = pd.DataFrame(
    svm_grid.cv_results_
)[[
    "params",
    "mean_test_score",
    "rank_test_score"
]]

svm_results.to_csv(
    os.path.join(BASE_DIR, "svm_grid_results.csv"),
    index=False
)

print("Saved: svm_grid_results.csv")


# =====================================================
# QUESTION 3: IMBALANCE COMPARISON
# =====================================================

print("\n========== QUESTION 3 ==========")

# Model 1: Normal tuned Random Forest
rf_normal = best_rf


# Model 2: Balanced Random Forest
rf_balanced = RandomForestClassifier(
    **random_search.best_params_,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

rf_balanced.fit(X_train, y_train)


# Model 3: SMOTE on training data only
smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)

rf_smote = RandomForestClassifier(
    **random_search.best_params_,
    random_state=42,
    n_jobs=-1
)

rf_smote.fit(X_train_smote, y_train_smote)


print("Original training class distribution:")
print(y_train.value_counts())

print("\nSMOTE training class distribution:")
print(pd.Series(y_train_smote).value_counts())


# Compare models
imbalance_models = {
    "Normal Random Forest": rf_normal,
    "Balanced Random Forest": rf_balanced,
    "SMOTE Random Forest": rf_smote
}

imbalance_results = []

for name, model in imbalance_models.items():

    predictions = model.predict(X_test)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    imbalance_results.append({
        "Model": name,
        "Test_Precision": precision,
        "Test_Recall": recall,
        "Test_F1": f1
    })


imbalance_df = pd.DataFrame(imbalance_results)

imbalance_df.to_csv(
    os.path.join(BASE_DIR, "imbalance_compare.csv"),
    index=False
)

print("\nImbalance Comparison:")
print(imbalance_df.round(4).to_string(index=False))

print("\nSaved: imbalance_compare.csv")


# =====================================================
# QUESTION 4: RANDOM FOREST VS SVM
# =====================================================

print("\n========== QUESTION 4 ==========")

tuned_models = {
    "Tuned Random Forest": best_rf,
    "Tuned SVM": best_svm
}

tuning_results = []

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

for name, model in tuned_models.items():

    # Train F1
    train_predictions = model.predict(X_train)

    train_f1 = f1_score(
        y_train,
        train_predictions,
        zero_division=0
    )

    # Cross-validation F1
    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
        n_jobs=-1
    )

    cv_f1 = np.mean(cv_scores)

    # Test F1
    test_predictions = model.predict(X_test)

    test_f1 = f1_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    # Train-test gap
    gap = abs(train_f1 - test_f1)

    tuning_results.append({
        "Model": name,
        "Train_F1": train_f1,
        "CV_F1": cv_f1,
        "Test_F1": test_f1,
        "Train_Test_Gap": gap
    })


tuning_df = pd.DataFrame(tuning_results)

tuning_df.to_csv(
    os.path.join(BASE_DIR, "tuning_gap.csv"),
    index=False
)

print("Tuning Gap Comparison:")
print(tuning_df.round(4).to_string(index=False))


# Select model with smaller train-test gap
best_index = tuning_df["Train_Test_Gap"].idxmin()

best_model_name = tuning_df.loc[
    best_index, "Model"
]

final_model = tuned_models[best_model_name]

joblib.dump(
    final_model,
    os.path.join(BASE_DIR, "churn_final.joblib")
)

print("\nSelected Model:", best_model_name)
print("Saved: churn_final.joblib")


# =====================================================
# PREDICT CHURN FOR 3 NEW SUBSCRIBERS
# =====================================================

print("\n========== NEW SUBSCRIBER PREDICTIONS ==========")

new_subscribers = pd.DataFrame({
    "tenure_months": [3, 24, 48],

    "monthly_recharge_inr": [199, 499, 799],

    "data_gb_used": [10, 30, 50],

    "complaints_last_90d": [5, 2, 0],

    "plan_type": [
        "Prepaid_Basic",
        "Prepaid_Plus",
        "Postpaid"
    ]
})

new_X = pd.get_dummies(
    new_subscribers,
    columns=["plan_type"],
    dtype=int
)

new_X = new_X.reindex(
    columns=X_train.columns,
    fill_value=0
)

loaded_model = joblib.load(
    os.path.join(BASE_DIR, "churn_final.joblib")
)

predictions = loaded_model.predict(new_X)

new_subscribers["Predicted_Churn"] = predictions

new_subscribers["Churn_Status"] = (
    new_subscribers["Predicted_Churn"]
    .map({
        0: "Not Churned",
        1: "Churned"
    })
)

print(new_subscribers.to_string(index=False))


# =====================================================
# FINAL OUTPUT
# =====================================================

print("\n========== ALL TASKS COMPLETED ==========")

print("1. recharge_churn.csv")
print("2. svm_grid_results.csv")
print("3. imbalance_compare.csv")
print("4. tuning_gap.csv")
print("5. churn_final.joblib")
