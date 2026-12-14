import json
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class ThresholdModel:
    """Single-column threshold classifier learned from data (no scikit-learn)."""

    def __init__(self, n_thresholds=100):
        self.n_thresholds = n_thresholds
        self.threshold = None
        self.direction = None
        self.train_accuracy = None

    def fit(self, X, y):
        x_arr = np.asarray(X, dtype=float).ravel()
        y_arr = np.asarray(y, dtype=int).ravel()

        thresholds = np.linspace(x_arr.min(), x_arr.max(), self.n_thresholds)
        best_acc = -1.0
        best_threshold = None
        best_direction = None

        for t in thresholds:
            for direction in ("<=", ">="):
                preds = (x_arr <= t).astype(int) if direction == "<=" else (x_arr >= t).astype(int)
                acc = float(np.mean(preds == y_arr))
                if acc > best_acc:
                    best_acc = acc
                    best_threshold = float(t)
                    best_direction = direction

        self.threshold = best_threshold
        self.direction = best_direction
        self.train_accuracy = best_acc
        return self

    def predict(self, X):
        x_arr = np.asarray(X, dtype=float).ravel()
        if self.direction == "<=":
            return (x_arr <= self.threshold).astype(int)
        return (x_arr >= self.threshold).astype(int)


def load_data(filepath=None):
    if filepath is None:
        filepath = os.path.join(BASE_DIR, "fest_registrations.csv")
    return pd.read_csv(filepath)


def preprocess(df, train_size=210):
    feature_cols = ["reg_days_before", "hostel_distance_km"]
    X = df[feature_cols]
    y = df["attended"]

    X_train = X.iloc[:train_size].reset_index(drop=True)
    X_test = X.iloc[train_size:].reset_index(drop=True)
    y_train = y.iloc[:train_size].reset_index(drop=True)
    y_test = y.iloc[train_size:].reset_index(drop=True)
    return X_train, X_test, y_train, y_test


def train(X_train, y_train):
    models = {}
    for col in X_train.columns:
        model = ThresholdModel(n_thresholds=100)
        model.fit(X_train[col].to_numpy(), y_train.to_numpy())
        models[col] = model
    return models


def evaluate(models, X_test, y_test):
    best_feature = None
    best_model = None
    best_acc = -1.0

    for col, model in models.items():
        preds = model.predict(X_test[col].to_numpy())
        acc = float(np.mean(preds == y_test.to_numpy()))
        print(
            f"  Feature: {col:<20} | Rule: x {model.direction} {model.threshold:.4f} "
            f"| Test Accuracy: {acc * 100:.2f}%"
        )
        if acc > best_acc:
            best_acc = acc
            best_feature = col
            best_model = model

    return best_feature, best_model, best_acc


def save_model(feature, model, test_accuracy, filepath=None):
    if filepath is None:
        filepath = os.path.join(BASE_DIR, "fest_model.json")
    payload = {
        "feature": feature,
        "threshold": model.threshold,
        "direction": model.direction,
        "train_accuracy": model.train_accuracy,
        "test_accuracy": test_accuracy,
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"  Saved best model ({feature}) to '{os.path.basename(filepath)}'.")


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = preprocess(df, train_size=210)
    models = train(X_train, y_train)
    best_feature, best_model, best_acc = evaluate(models, X_test, y_test)
    save_model(best_feature, best_model, best_acc)


if __name__ == "__main__":
    main()
