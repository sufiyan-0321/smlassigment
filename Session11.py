"""
Session11.py — Complete Assignment Solutions (Questions 1 to 4)
KNN, Naive Bayes (Gaussian & Multinomial) & 20 Newsgroups Text Classification
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_20newsgroups, load_digits
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# QUESTION 1:
# Load load_digits() in a notebook named 'knn_nb_digits.ipynb', split 75/25
# with stratify=y and random_state=42, fit StandardScaler on the training rows,
# and train KNeighborsClassifier(n_neighbors=5). Print the test accuracy and
# save a figure of 10 misclassified test digits, with true and predicted labels
# in the titles, as 'knn_errors.png'.
# ==============================================================================
print("=" * 72)
print("QUESTION 1: Digits KNN (k=5) & 10 Misclassified Digits -> 'knn_errors.png'")
print("=" * 72)

digits = load_digits()
X, y = digits.data, digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn5 = KNeighborsClassifier(n_neighbors=5)
knn5.fit(X_train_scaled, y_train)
y_pred_knn5 = knn5.predict(X_test_scaled)

acc_knn5 = float(accuracy_score(y_test, y_pred_knn5))
print(f"KNN (k=5) Test Accuracy: {acc_knn5 * 100:.2f}%")

mis_idx = np.where(y_pred_knn5 != y_test)[0]
print(f"Total misclassified test digits: {len(mis_idx)}")

fig, axes = plt.subplots(2, 5, figsize=(12, 5.2))
for i, ax in enumerate(axes.flat):
    if i < len(mis_idx):
        idx = mis_idx[i]
        ax.imshow(X_test[idx].reshape(8, 8), cmap="gray_r")
        ax.set_title(f"True: {y_test[idx]} | Pred: {y_pred_knn5[idx]}", fontsize=10, color="crimson")
    ax.axis("off")

plt.suptitle("10 Misclassified Test Digits (KNN, k=5)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "knn_errors.png"), dpi=150)
plt.close()
print("Saved misclassified digits figure to 'knn_errors.png'")


# ==============================================================================
# QUESTION 2:
# Hold out 20% of the training rows as a validation set. For k from 1 to 20
# and for the 'euclidean' and 'manhattan' metrics, record validation accuracy
# and plot both curves in 'k_vs_accuracy.png'. Pick the best pair and report
# its test accuracy once.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 2: KNN Validation Sweep (k=1..20, Metrics) -> 'k_vs_accuracy.png'")
print("=" * 72)

X_tr_sub, X_val_sub, y_tr_sub, y_val_sub = train_test_split(
    X_train, y_train, test_size=0.20, stratify=y_train, random_state=42
)

sub_scaler = StandardScaler()
X_tr_sub_s = sub_scaler.fit_transform(X_tr_sub)
X_val_sub_s = sub_scaler.transform(X_val_sub)

k_values = list(range(1, 21))
val_acc_euclidean = []
val_acc_manhattan = []

best_val_acc = -1.0
best_k = None
best_metric = None

for metric, store in [("euclidean", val_acc_euclidean), ("manhattan", val_acc_manhattan)]:
    for k in k_values:
        clf = KNeighborsClassifier(n_neighbors=k, metric=metric)
        clf.fit(X_tr_sub_s, y_tr_sub)
        v_acc = float(accuracy_score(y_val_sub, clf.predict(X_val_sub_s)))
        store.append(v_acc)
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            best_k = k
            best_metric = metric

plt.figure(figsize=(9.5, 5.5))
plt.plot(k_values, val_acc_euclidean, marker="o", linewidth=2, label="Euclidean")
plt.plot(k_values, val_acc_manhattan, marker="s", linewidth=2, label="Manhattan")
plt.axvline(best_k, color="crimson", linestyle="--", label=f"Best: k={best_k}, {best_metric} (val={best_val_acc*100:.2f}%)")
plt.xticks(k_values)
plt.xlabel("Number of Neighbors (k)")
plt.ylabel("Validation Accuracy")
plt.title("KNN Validation Accuracy vs. k (Euclidean vs. Manhattan)")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "k_vs_accuracy.png"), dpi=150)
plt.close()

# Evaluate best pair once on test set (fitted on full training set)
best_knn = KNeighborsClassifier(n_neighbors=best_k, metric=best_metric)
best_knn.fit(X_train_scaled, y_train)
best_knn_test_acc = float(accuracy_score(y_test, best_knn.predict(X_test_scaled)))

print(f"Best Pair: k={best_k}, metric='{best_metric}' (Validation Accuracy={best_val_acc * 100:.2f}%)")
print(f"Best KNN Test Accuracy (evaluated once): {best_knn_test_acc * 100:.2f}%")
print("Saved validation curve to 'k_vs_accuracy.png'")


# ==============================================================================
# QUESTION 3:
# Train GaussianNB and MultinomialNB on the unscaled digits pixels, and save
# 'digit_model_compare.csv' with train accuracy, test accuracy and
# fit-plus-predict time (time.perf_counter) for those two and for your best
# KNN. Constraint: MultinomialNB cannot take negative values, so do not feed
# it the scaled data.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 3: GaussianNB vs MultinomialNB vs Best KNN -> 'digit_model_compare.csv'")
print("=" * 72)


def benchmark_model(name, model, X_tr, y_tr, X_te, y_te):
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    tr_pred = model.predict(X_tr)
    te_pred = model.predict(X_te)
    elapsed = time.perf_counter() - t0
    return {
        "model": name,
        "train_accuracy": float(accuracy_score(y_tr, tr_pred)),
        "test_accuracy": float(accuracy_score(y_te, te_pred)),
        "fit_predict_time_sec": float(elapsed),
    }


compare_rows = [
    benchmark_model("GaussianNB (unscaled)", GaussianNB(), X_train, y_train, X_test, y_test),
    benchmark_model("MultinomialNB (unscaled)", MultinomialNB(), X_train, y_train, X_test, y_test),
    benchmark_model(
        f"Best KNN (k={best_k}, {best_metric}, scaled)",
        KNeighborsClassifier(n_neighbors=best_k, metric=best_metric),
        X_train_scaled,
        y_train,
        X_test_scaled,
        y_test,
    ),
]

compare_df = pd.DataFrame(compare_rows)
compare_df.to_csv(os.path.join(BASE_DIR, "digit_model_compare.csv"), index=False)
print(compare_df.to_string(index=False))
print("\nSaved comparison table to 'digit_model_compare.csv'")


# ==============================================================================
# QUESTION 4:
# Build text classification with fetch_20newsgroups(
#   categories=['sci.space','rec.autos'], remove=('headers','footers','quotes')
# ) for the train and test subsets, CountVectorizer(stop_words='english')
# fitted on the training texts only, and MultinomialNB. Report test accuracy,
# and print the predicted category for 3 sentences you write yourself.
# ==============================================================================
print("\n" + "=" * 72)
print("QUESTION 4: 20 Newsgroups Text Classification (CountVectorizer + MultinomialNB)")
print("=" * 72)

categories = ["sci.space", "rec.autos"]
news_train = fetch_20newsgroups(
    subset="train",
    categories=categories,
    remove=("headers", "footers", "quotes"),
)
news_test = fetch_20newsgroups(
    subset="test",
    categories=categories,
    remove=("headers", "footers", "quotes"),
)

vectorizer = CountVectorizer(stop_words="english")
X_news_train = vectorizer.fit_transform(news_train.data)
X_news_test = vectorizer.transform(news_test.data)

nb_text = MultinomialNB()
nb_text.fit(X_news_train, news_train.target)
news_acc = float(accuracy_score(news_test.target, nb_text.predict(X_news_test)))

print(f"20 Newsgroups Test Accuracy: {news_acc * 100:.2f}%")

custom_sentences = [
    "NASA launched a new telescope to study distant exoplanets in deep orbit.",
    "My sedan needs new brake pads and an oil change before the highway trip.",
    "Astronauts aboard the space station conducted a zero-gravity satellite repair.",
]
X_custom = vectorizer.transform(custom_sentences)
custom_preds = nb_text.predict(X_custom)

print("\nPredictions for 3 custom sentences:")
for idx, (sent, pred_idx) in enumerate(zip(custom_sentences, custom_preds), start=1):
    print(f"  {idx}. [{news_train.target_names[pred_idx]}] <- \"{sent}\"")
