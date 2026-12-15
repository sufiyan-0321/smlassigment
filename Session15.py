"""
Session15.py — Complete Assignment Solutions (Questions 1 to 4)
AdaBoost, Gradient Boosting, Staged Predict & Ensemble Comparison (Titanic)
"""

import os
import time
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# QUESTION 1:
# Load sns.load_dataset('titanic') in a notebook named 'titanic_boosting.ipynb'
# and keep survived, pclass, sex, age, sibsp, parch, fare and embarked. Fill
# age with the median and embarked with the mode, one-hot encode sex and
# embarked, and split 75/25 with stratify=y and random_state=42. Save the
# prepared data as 'titanic_ready.csv'.
# ==============================================================================
print("=" * 72)
print("QUESTION 1: Prepare Titanic Dataset -> 'titanic_ready.csv'")
print("=" * 72)

raw = sns.load_dataset("titanic")
cols = ["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
df = raw[cols].copy()

df["age"] = df["age"].fillna(df["age"].median())
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

df_ready = pd.get_dummies(df, columns=["sex", "embarked"], dtype=int)
df_ready.to_csv(os.path.join(BASE_DIR, "titanic_ready.csv"), index=False)

X = df_ready.drop(columns=["survived"])
y = df_ready["survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

print(f"Prepared shape: {df_ready.shape} | Missing values: {int(df_ready.isna().sum().sum())}")
print(f"Train shape   : {X_train.shape} | Test shape: {X_test.shape}")
print("Saved prepared dataset to 'titanic_ready.csv'")


# ==============================================================================
# QUESTION 2:
# Train a single DecisionTreeClassifier(max_depth=1) stump and then
# AdaBoostClassifier(n_estimators=50, learning_rate=1.0, random_state=42) on
# the prepared Titanic split. Save 'adaboost_vs_stump.csv' with train and test
# accuracy for both models, and print the first 5 values of the boosted
# model's estimator_weights_.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 2: Decision Stump vs AdaBoost -> 'adaboost_vs_stump.csv'")
print("=" * 72)

stump = DecisionTreeClassifier(max_depth=1, random_state=42).fit(X_train, y_train)
ada = AdaBoostClassifier(n_estimators=50, learning_rate=1.0, random_state=42).fit(X_train, y_train)

stump_df = pd.DataFrame([
    {
        "model": "DecisionTreeClassifier(max_depth=1)",
        "train_accuracy": float(accuracy_score(y_train, stump.predict(X_train))),
        "test_accuracy": float(accuracy_score(y_test, stump.predict(X_test))),
    },
    {
        "model": "AdaBoostClassifier(n_estimators=50)",
        "train_accuracy": float(accuracy_score(y_train, ada.predict(X_train))),
        "test_accuracy": float(accuracy_score(y_test, ada.predict(X_test))),
    },
])

stump_df.to_csv(os.path.join(BASE_DIR, "adaboost_vs_stump.csv"), index=False)
print(stump_df.to_string(index=False))
print("\nFirst 5 estimator_weights_ of AdaBoost:", np.round(ada.estimator_weights_[:5], 6))
print("Saved comparison to 'adaboost_vs_stump.csv'")


# ==============================================================================
# QUESTION 3:
# Train GradientBoostingClassifier(n_estimators=200, learning_rate=0.1,
# max_depth=3, random_state=42) and use staged_predict to compute train and
# test accuracy after each tree. Plot both curves in 'gb_staged_accuracy.png'
# and mark the tree count where test accuracy peaks with a vertical line.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 3: GradientBoosting staged_predict -> 'gb_staged_accuracy.png'")
print("=" * 72)

gb = GradientBoostingClassifier(
    n_estimators=200, learning_rate=0.1, max_depth=3, random_state=42
)
gb.fit(X_train, y_train)

train_staged_acc = [float(accuracy_score(y_train, y_p)) for y_p in gb.staged_predict(X_train)]
test_staged_acc = [float(accuracy_score(y_test, y_p)) for y_p in gb.staged_predict(X_test)]

trees = np.arange(1, 201)
peak_idx = int(np.argmax(test_staged_acc))
peak_trees = int(trees[peak_idx])
peak_test_acc = float(test_staged_acc[peak_idx])

plt.figure(figsize=(9.5, 5.5))
plt.plot(trees, train_staged_acc, linewidth=2, label="Train Accuracy")
plt.plot(trees, test_staged_acc, linewidth=2, label="Test Accuracy")
plt.axvline(
    peak_trees,
    color="crimson",
    linestyle="--",
    linewidth=1.8,
    label=f"Peak Test Accuracy: {peak_test_acc * 100:.2f}% at {peak_trees} trees",
)
plt.xlabel("Number of Trees")
plt.ylabel("Accuracy")
plt.title("Gradient Boosting Staged Accuracy (1 to 200 Trees)")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "gb_staged_accuracy.png"), dpi=150)
plt.close()

print(f"Peak Test Accuracy: {peak_test_acc * 100:.2f}% at {peak_trees} trees")
print("Saved staged accuracy curve to 'gb_staged_accuracy.png'")


# ==============================================================================
# QUESTION 4:
# Compare a decision tree, a RandomForestClassifier(n_estimators=100,
# random_state=42), AdaBoost and Gradient Boosting on the same split in
# 'boosting_compare.csv' (train accuracy, test accuracy, training time). Save
# the best model as 'titanic_boost.joblib' and predict survival for 3
# passengers you invent.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 4: 4-Model Comparison -> 'boosting_compare.csv' & 'titanic_boost.joblib'")
print("=" * 72)

candidates = [
    ("DecisionTreeClassifier", DecisionTreeClassifier(random_state=42)),
    ("RandomForestClassifier(n=100)", RandomForestClassifier(n_estimators=100, random_state=42)),
    ("AdaBoostClassifier(n=50)", AdaBoostClassifier(n_estimators=50, learning_rate=1.0, random_state=42)),
    ("GradientBoostingClassifier(n=200)", GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=42)),
]

compare_rows = []
fitted_models = {}

for name, clf in candidates:
    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    tr_acc = float(accuracy_score(y_train, clf.predict(X_train)))
    te_acc = float(accuracy_score(y_test, clf.predict(X_test)))

    fitted_models[name] = clf
    compare_rows.append({
        "model": name,
        "train_accuracy": tr_acc,
        "test_accuracy": te_acc,
        "train_time_sec": train_time,
    })

compare_df = pd.DataFrame(compare_rows)
compare_df.to_csv(os.path.join(BASE_DIR, "boosting_compare.csv"), index=False)
print(compare_df.to_string(index=False))

best_idx = int(compare_df["test_accuracy"].idxmax())
best_name = compare_df.loc[best_idx, "model"]
best_model = fitted_models[best_name]

joblib.dump(best_model, os.path.join(BASE_DIR, "titanic_boost.joblib"))
print(f"\nBest Model: {best_name} (Test Accuracy: {compare_df.loc[best_idx, 'test_accuracy'] * 100:.2f}%)")
print("Saved best model to 'titanic_boost.joblib'")

invented_raw = pd.DataFrame([
    {"pclass": 1, "sex": "female", "age": 26.0, "sibsp": 0, "parch": 0, "fare": 120.0, "embarked": "C"},
    {"pclass": 3, "sex": "male", "age": 32.0, "sibsp": 0, "parch": 0, "fare": 7.8, "embarked": "S"},
    {"pclass": 2, "sex": "female", "age": 8.0, "sibsp": 1, "parch": 2, "fare": 30.0, "embarked": "Q"},
])
invented_encoded = pd.get_dummies(invented_raw, columns=["sex", "embarked"], dtype=int).reindex(columns=X.columns, fill_value=0)
preds = best_model.predict(invented_encoded)
probs = best_model.predict_proba(invented_encoded)[:, 1]

print("\nSurvival Predictions for 3 Invented Passengers:")
for i in range(len(invented_raw)):
    r = invented_raw.iloc[i]
    label = "Survived (1)" if preds[i] == 1 else "Did Not Survive (0)"
    print(
        f"  Passenger {i + 1} (pclass={r['pclass']}, sex={r['sex']}, age={r['age']}, "
        f"fare={r['fare']}, embarked={r['embarked']}) -> {label} (P={probs[i]*100:.2f}%)"
    )
