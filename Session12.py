"""
Session12.py — Complete Assignment Solutions (Questions 1 to 4)
Decision Tree Classifier, Plot Tree, Gini vs Entropy & Pruning (Penguins Dataset)
"""

import os
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# QUESTION 1:
# Load sns.load_dataset('penguins') in a notebook named 'penguin_tree.ipynb'
# and drop rows with missing values, leaving 333. One-hot encode island and
# sex with pd.get_dummies, split 75/25 with stratify=y and random_state=42,
# and train an unlimited DecisionTreeClassifier(random_state=42) to predict
# species. Print its depth, leaf count and train and test accuracy.
# ==============================================================================
print("=" * 72)
print("QUESTION 1: Unlimited DecisionTreeClassifier on Penguins (333 rows)")
print("=" * 72)

df = sns.load_dataset("penguins").dropna().reset_index(drop=True)
assert len(df) == 333, f"Expected 333 rows, got {len(df)}"

X = pd.get_dummies(df.drop(columns=["species"]), columns=["island", "sex"], dtype=int)
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

tree_unlim = DecisionTreeClassifier(random_state=42)
tree_unlim.fit(X_train, y_train)

unlim_depth = tree_unlim.get_depth()
unlim_leaves = tree_unlim.get_n_leaves()
unlim_train_acc = float(accuracy_score(y_train, tree_unlim.predict(X_train)))
unlim_test_acc = float(accuracy_score(y_test, tree_unlim.predict(X_test)))

print(f"Rows after dropna() : {len(df)} (Train: {len(X_train)}, Test: {len(X_test)})")
print(f"Tree Depth          : {unlim_depth}")
print(f"Leaf Count          : {unlim_leaves}")
print(f"Train Accuracy      : {unlim_train_acc * 100:.2f}%")
print(f"Test  Accuracy      : {unlim_test_acc * 100:.2f}%")


# ==============================================================================
# QUESTION 2:
# Train a tree with max_depth=3 on the same split, draw it with
# plot_tree(model, feature_names=X.columns, class_names=model.classes_, filled=True)
# at figsize=(16, 8), and save it as 'penguin_tree.png'. Also print its decision
# rules as text with export_text, and its test accuracy.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 2: Decision Tree (max_depth=3) -> 'penguin_tree.png' & Rules")
print("=" * 72)

tree_d3 = DecisionTreeClassifier(max_depth=3, random_state=42)
tree_d3.fit(X_train, y_train)

d3_test_acc = float(accuracy_score(y_test, tree_d3.predict(X_test)))
print(f"max_depth=3 Test Accuracy: {d3_test_acc * 100:.2f}%\n")
print("Decision Rules (export_text):")
print(export_text(tree_d3, feature_names=list(X.columns)))

plt.figure(figsize=(16, 8))
plot_tree(
    tree_d3,
    feature_names=list(X.columns),
    class_names=list(tree_d3.classes_),
    filled=True,
    rounded=True,
    fontsize=9,
)
plt.title("Penguin Species Decision Tree (max_depth=3)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "penguin_tree.png"), dpi=150)
plt.close()
print("Saved tree diagram to 'penguin_tree.png'")


# ==============================================================================
# QUESTION 3:
# Compare criterion='gini' and criterion='entropy' for max_depth from 1 to 6
# on the same split. Save the test accuracy of all 12 trees in
# 'gini_vs_entropy.csv' and plot both criteria as two lines against depth in
# 'gini_vs_entropy.png'.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 3: Gini vs Entropy (Depth 1 to 6) -> 'gini_vs_entropy.csv' & '.png'")
print("=" * 72)

depths = list(range(1, 7))
rows = []
for crit in ["gini", "entropy"]:
    for d in depths:
        clf = DecisionTreeClassifier(criterion=crit, max_depth=d, random_state=42)
        clf.fit(X_train, y_train)
        acc = float(accuracy_score(y_test, clf.predict(X_test)))
        rows.append({"depth": d, "criterion": crit, "test_accuracy": acc})

crit_df = pd.DataFrame(rows)
crit_df.to_csv(os.path.join(BASE_DIR, "gini_vs_entropy.csv"), index=False)
print(crit_df.to_string(index=False))

gini_accs = crit_df[crit_df["criterion"] == "gini"]["test_accuracy"].to_numpy()
entropy_accs = crit_df[crit_df["criterion"] == "entropy"]["test_accuracy"].to_numpy()

plt.figure(figsize=(8.5, 5.2))
plt.plot(depths, gini_accs, marker="o", linewidth=2.2, label="Gini")
plt.plot(depths, entropy_accs, marker="s", linewidth=2.2, linestyle="--", label="Entropy")
plt.xticks(depths)
plt.xlabel("max_depth")
plt.ylabel("Test Accuracy")
plt.title("Decision Tree Test Accuracy: Gini vs. Entropy (Depth 1–6)")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "gini_vs_entropy.png"), dpi=150)
plt.close()
print("\nSaved 'gini_vs_entropy.csv' and 'gini_vs_entropy.png'")


# ==============================================================================
# QUESTION 4:
# Prune the tree with max_depth=4 and min_samples_leaf=5, then print leaf count
# and test accuracy before and after pruning. Draw a bar chart of the pruned
# tree's feature_importances_ in 'tree_importance.png', and save the model as
# 'penguin_tree.joblib'.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 4: Pruned Tree (max_depth=4, min_samples_leaf=5) & Feature Importance")
print("=" * 72)

tree_pruned = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=42)
tree_pruned.fit(X_train, y_train)

pruned_leaves = tree_pruned.get_n_leaves()
pruned_test_acc = float(accuracy_score(y_test, tree_pruned.predict(X_test)))

print(f"Before Pruning (unlimited) -> Leaves: {unlim_leaves}, Test Accuracy: {unlim_test_acc * 100:.2f}%")
print(f"After  Pruning (d=4, l=5)  -> Leaves: {pruned_leaves}, Test Accuracy: {pruned_test_acc * 100:.2f}%")

imp_df = pd.DataFrame({
    "feature": X.columns,
    "importance": tree_pruned.feature_importances_,
}).sort_values(by="importance", ascending=False)

print("\nPruned Tree Feature Importances:")
print(imp_df.to_string(index=False))

plt.figure(figsize=(9.5, 5.2))
plt.barh(imp_df["feature"][::-1], imp_df["importance"][::-1], color="teal", edgecolor="black", alpha=0.85)
plt.xlabel("Feature Importance")
plt.title("Pruned Penguin Decision Tree Feature Importances")
plt.grid(axis="x", linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "tree_importance.png"), dpi=150)
plt.close()

joblib.dump(tree_pruned, os.path.join(BASE_DIR, "penguin_tree.joblib"))
print("\nSaved 'tree_importance.png' and 'penguin_tree.joblib'")
