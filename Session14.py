"""
Session14.py — Complete Assignment Solutions (Questions 1 to 4)
Random Forest, OOB Tuning, Heatmap & Feature Importance (Ahmedabad Tiffin Service)
"""

import os
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# QUESTION 1:
# Generate 3,000 orders of a fictional Ahmedabad tiffin service in a notebook
# named 'tiffin_forest.ipynb', with distance_km (0.5 to 12), hour (11 to 21),
# rain (0 or 1), kitchen_queue (0 to 15) and area (4 areas). Make late (1 or 0)
# more likely with distance, rain and queue, so about 25% are late, using
# np.random.seed(42). Save as 'tiffin_orders.csv'.
# ==============================================================================
print("=" * 72)
print("QUESTION 1: Generate 3,000 Ahmedabad Tiffin Orders -> 'tiffin_orders.csv'")
print("=" * 72)

np.random.seed(42)

n_orders = 3000
distance_km = np.round(np.random.uniform(0.5, 12.0, size=n_orders), 2)
hour = np.random.randint(11, 22, size=n_orders)
rain = np.random.choice([0, 1], size=n_orders, p=[0.78, 0.22])
kitchen_queue = np.random.randint(0, 16, size=n_orders)
area = np.random.choice(["Navrangpura", "Satellite", "Maninagar", "Bopal"], size=n_orders)

z = -3.90 + 0.22 * distance_km + 1.15 * rain + 0.14 * kitchen_queue
prob_late = 1.0 / (1.0 + np.exp(-z))
late = (np.random.rand(n_orders) < prob_late).astype(int)

df = pd.DataFrame({
    "distance_km": distance_km,
    "hour": hour,
    "rain": rain,
    "kitchen_queue": kitchen_queue,
    "area": area,
    "late": late,
})

csv_path = os.path.join(BASE_DIR, "tiffin_orders.csv")
df.to_csv(csv_path, index=False)
print(f"Saved {len(df)} orders to 'tiffin_orders.csv'")
print(f"Late rate: {df['late'].mean() * 100:.2f}% ({int(df['late'].sum())} / {len(df)})")


# ==============================================================================
# QUESTION 2:
# One-hot encode area with pd.get_dummies, split 75/25 with stratify=y and
# random_state=42, and train a single DecisionTreeClassifier(random_state=42)
# and a RandomForestClassifier(n_estimators=100, random_state=42). Save
# 'tree_vs_forest.csv' with the train accuracy, test accuracy and gap between
# them for both models.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 2: DecisionTree vs RandomForest -> 'tree_vs_forest.csv'")
print("=" * 72)

X = pd.get_dummies(df.drop(columns=["late"]), columns=["area"], dtype=int)
y = df["late"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

dt = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)

compare_rows = []
for name, model in [("DecisionTreeClassifier", dt), ("RandomForestClassifier(n=100)", rf)]:
    tr_acc = float(accuracy_score(y_train, model.predict(X_train)))
    te_acc = float(accuracy_score(y_test, model.predict(X_test)))
    compare_rows.append({
        "model": name,
        "train_accuracy": tr_acc,
        "test_accuracy": te_acc,
        "gap": tr_acc - te_acc,
    })

tree_vs_forest_df = pd.DataFrame(compare_rows)
tree_vs_forest_df.to_csv(os.path.join(BASE_DIR, "tree_vs_forest.csv"), index=False)
print(tree_vs_forest_df.to_string(index=False))
print("\nSaved comparison to 'tree_vs_forest.csv'")


# ==============================================================================
# QUESTION 3:
# Loop n_estimators over 10, 50, 100 and 200 and max_depth over 3, 5, 8 and
# None, with oob_score=True, and save 'forest_tuning.csv' with train accuracy,
# OOB score and test accuracy for all 16 combinations. Plot a heatmap of the
# test accuracy in 'forest_heatmap.png'.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 3: Random Forest OOB Tuning (16 Combos) -> 'forest_tuning.csv' & Heatmap")
print("=" * 72)

n_estimators_list = [10, 50, 100, 200]
max_depth_list = [3, 5, 8, None]

tuning_rows = []
for n_est in n_estimators_list:
    for depth in max_depth_list:
        clf = RandomForestClassifier(
            n_estimators=n_est,
            max_depth=depth,
            oob_score=True,
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)
        tr_acc = float(accuracy_score(y_train, clf.predict(X_train)))
        te_acc = float(accuracy_score(y_test, clf.predict(X_test)))
        oob = float(clf.oob_score_)
        tuning_rows.append({
            "n_estimators": n_est,
            "max_depth": "None" if depth is None else str(depth),
            "train_accuracy": tr_acc,
            "oob_score": oob,
            "test_accuracy": te_acc,
        })

tuning_df = pd.DataFrame(tuning_rows)
tuning_df.to_csv(os.path.join(BASE_DIR, "forest_tuning.csv"), index=False)
print(tuning_df.to_string(index=False))

heatmap_pivot = tuning_df.pivot(index="max_depth", columns="n_estimators", values="test_accuracy")
heatmap_pivot = heatmap_pivot.reindex(["3", "5", "8", "None"])

plt.figure(figsize=(8.5, 5.5))
sns.heatmap(heatmap_pivot, annot=True, fmt=".4f", cmap="YlGnBu", cbar_kws={"label": "Test Accuracy"})
plt.title("Random Forest Test Accuracy Heatmap (n_estimators vs. max_depth)")
plt.xlabel("n_estimators")
plt.ylabel("max_depth")
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "forest_heatmap.png"), dpi=150)
plt.close()
print("\nSaved 'forest_tuning.csv' and 'forest_heatmap.png'")


# ==============================================================================
# QUESTION 4:
# Refit the best combination and draw a bar chart of its feature_importances_
# in 'tiffin_importance.png'. Save the model as 'tiffin_late_rf.joblib' and
# predict the late probability for 3 orders you invent. Constraint: choose the
# best combination by OOB score, not test accuracy.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 4: Best OOB Model, Feature Importance & 3 Invented Predictions")
print("=" * 72)

best_row = tuning_df.loc[tuning_df["oob_score"].idxmax()]
best_n_est = int(best_row["n_estimators"])
best_depth_str = str(best_row["max_depth"])
best_depth = None if best_depth_str == "None" else int(best_depth_str)

print(
    f"Best Combination by OOB Score: n_estimators={best_n_est}, max_depth={best_depth_str} "
    f"(OOB={best_row['oob_score']:.4f}, Test Acc={best_row['test_accuracy']:.4f})"
)

best_rf = RandomForestClassifier(
    n_estimators=best_n_est,
    max_depth=best_depth,
    oob_score=True,
    random_state=42,
    n_jobs=-1,
)
best_rf.fit(X_train, y_train)

imp_df = pd.DataFrame({
    "feature": X.columns,
    "importance": best_rf.feature_importances_,
}).sort_values(by="importance", ascending=False)

print("\nFeature Importances:")
print(imp_df.to_string(index=False))

plt.figure(figsize=(9.5, 5.2))
plt.barh(imp_df["feature"][::-1], imp_df["importance"][::-1], color="darkorange", edgecolor="black", alpha=0.85)
plt.xlabel("Feature Importance")
plt.title(f"Best Random Forest Feature Importances (n={best_n_est}, depth={best_depth_str})")
plt.grid(axis="x", linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "tiffin_importance.png"), dpi=150)
plt.close()

joblib.dump(best_rf, os.path.join(BASE_DIR, "tiffin_late_rf.joblib"))

invented_raw = pd.DataFrame([
    {"distance_km": 1.5, "hour": 12, "rain": 0, "kitchen_queue": 2, "area": "Navrangpura"},
    {"distance_km": 6.5, "hour": 13, "rain": 0, "kitchen_queue": 9, "area": "Satellite"},
    {"distance_km": 11.2, "hour": 20, "rain": 1, "kitchen_queue": 14, "area": "Bopal"},
])
invented_encoded = pd.get_dummies(invented_raw, columns=["area"], dtype=int).reindex(columns=X.columns, fill_value=0)
late_probs = best_rf.predict_proba(invented_encoded)[:, 1]

print("\nPredicted Late Probability for 3 Invented Orders:")
for i, prob in enumerate(late_probs):
    r = invented_raw.iloc[i]
    print(
        f"  Order {i + 1}: dist={r['distance_km']} km, hour={r['hour']}, rain={r['rain']}, "
        f"queue={r['kitchen_queue']}, area={r['area']} -> P(late) = {prob * 100:.2f}%"
    )

print("\nSaved 'tiffin_importance.png' and 'tiffin_late_rf.joblib'")
