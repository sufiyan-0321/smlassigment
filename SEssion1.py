"""
SEssion1.py — Complete Assignment Solutions (Questions 1, 2, 3, 4)
Constraint: No scikit-learn used.
"""

import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# QUESTION 3:
# Generate 300 college-fest registrations for a fictional college in a notebook
# named 'ml_intro_fest.ipynb', with reg_days_before (0 to 30),
# hostel_distance_km (0.5 to 15) and attended (1 or 0). Make attended 1 for
# about 70% of students within 6 km and about 25% of those farther away, using
# np.random.seed(42). Save it as 'fest_registrations.csv'.
# ==============================================================================
def answer_q3():
    print("=" * 65)
    print("QUESTION 3: Generate 300 College-Fest Registrations")
    print("=" * 65)

    np.random.seed(42)
    n_students = 300
    reg_days_before = np.random.randint(0, 31, size=n_students)
    hostel_distance_km = np.round(np.random.uniform(0.5, 15.0, size=n_students), 2)

    probs = np.where(hostel_distance_km <= 6.0, 0.70, 0.25)
    attended = (np.random.rand(n_students) < probs).astype(int)

    df = pd.DataFrame({
        "reg_days_before": reg_days_before,
        "hostel_distance_km": hostel_distance_km,
        "attended": attended,
    })

    csv_path = os.path.join(BASE_DIR, "fest_registrations.csv")
    df.to_csv(csv_path, index=False)

    within_6 = df[df["hostel_distance_km"] <= 6.0]
    beyond_6 = df[df["hostel_distance_km"] > 6.0]

    print("Saved 300 rows to 'fest_registrations.csv'")
    print(f"Within 6 km attended rate: {within_6['attended'].mean() * 100:.2f}% ({len(within_6)} students)")
    print(f"Beyond 6 km attended rate: {beyond_6['attended'].mean() * 100:.2f}% ({len(beyond_6)} students)")
    return df


# ==============================================================================
# QUESTION 4:
# Write a hand-coded rule predict_rule(row) in the traditional-programming
# style: predict attended = 1 when hostel_distance_km is below 5. Compute its
# accuracy on all 300 rows using plain Python or NumPy, and print 5 students
# the rule gets wrong.
# ==============================================================================
def predict_rule(row):
    return 1 if row["hostel_distance_km"] < 5 else 0


def answer_q4(df):
    print("\n" + "=" * 65)
    print("QUESTION 4: Hand-Coded Rule predict_rule(row)")
    print("=" * 65)

    rule_preds = np.array([predict_rule(row) for _, row in df.iterrows()])
    actual = df["attended"].to_numpy()
    accuracy = np.mean(rule_preds == actual)

    print(f"Rule Accuracy on all 300 rows: {accuracy * 100:.2f}%")

    wrong_indices = np.where(rule_preds != actual)[0][:5]
    print("\n5 students the rule gets wrong:")
    for idx in wrong_indices:
        row = df.iloc[idx]
        print(
            f"  Student #{idx:3d} | hostel_distance_km={row['hostel_distance_km']:5.2f}, "
            f"reg_days_before={int(row['reg_days_before']):2d} | "
            f"Actual={int(row['attended'])}, Rule Predicted={int(rule_preds[idx])}"
        )


# ==============================================================================
# QUESTION 1:
# Build a class ThresholdModel with fit(X, y) and predict(X) that learns, from
# data, the best cut-off for one column by trying 100 np.linspace thresholds
# in both directions. Train on the first 210 rows, test on the last 90, and
# report both columns' accuracy next to the rule's accuracy on the same 90.
# Constraint: no scikit-learn.
# ==============================================================================
class ThresholdModel:
    def __init__(self, n_thresholds=100):
        self.n_thresholds = n_thresholds
        self.threshold = None
        self.direction = None

    def fit(self, X, y):
        x_arr = np.asarray(X, dtype=float).ravel()
        y_arr = np.asarray(y, dtype=int).ravel()

        thresholds = np.linspace(x_arr.min(), x_arr.max(), self.n_thresholds)
        best_acc = -1.0
        best_t = None
        best_dir = None

        for t in thresholds:
            for direction in ("<=", ">="):
                preds = (x_arr <= t).astype(int) if direction == "<=" else (x_arr >= t).astype(int)
                acc = float(np.mean(preds == y_arr))
                if acc > best_acc:
                    best_acc = acc
                    best_t = float(t)
                    best_dir = direction

        self.threshold = best_t
        self.direction = best_dir
        return self

    def predict(self, X):
        x_arr = np.asarray(X, dtype=float).ravel()
        if self.direction == "<=":
            return (x_arr <= self.threshold).astype(int)
        return (x_arr >= self.threshold).astype(int)


def answer_q1(df):
    print("\n" + "=" * 65)
    print("QUESTION 1: ThresholdModel vs Hand-Coded Rule (Last 90 Rows)")
    print("=" * 65)

    train_df = df.iloc[:210]
    test_df = df.iloc[210:]

    y_train = train_df["attended"].to_numpy()
    y_test = test_df["attended"].to_numpy()

    model_days = ThresholdModel().fit(train_df["reg_days_before"].to_numpy(), y_train)
    acc_days = np.mean(model_days.predict(test_df["reg_days_before"].to_numpy()) == y_test)

    model_dist = ThresholdModel().fit(train_df["hostel_distance_km"].to_numpy(), y_train)
    acc_dist = np.mean(model_dist.predict(test_df["hostel_distance_km"].to_numpy()) == y_test)

    rule_preds_90 = np.array([predict_rule(row) for _, row in test_df.iterrows()])
    acc_rule_90 = np.mean(rule_preds_90 == y_test)

    print(
        f"Column 1 (reg_days_before) Accuracy    : {acc_days * 100:.2f}% "
        f"[learned: x {model_days.direction} {model_days.threshold:.4f}]"
    )
    print(
        f"Column 2 (hostel_distance_km) Accuracy : {acc_dist * 100:.2f}% "
        f"[learned: x {model_dist.direction} {model_dist.threshold:.4f}]"
    )
    print(f"Hand-Coded Rule (distance < 5) Accuracy: {acc_rule_90 * 100:.2f}% (same 90 rows)")


# ==============================================================================
# QUESTION 2:
# Organise the ML workflow as functions load_data, preprocess, train, evaluate
# and save_model in 'fest_pipeline.py', saving the best model to
# 'fest_model.json'. Then write 'predict_attendance.py', which loads that file
# and prints predictions for 3 students: (2 km, 3 days), (7 km, 10 days) and
# (12 km, 25 days).
# ==============================================================================
def answer_q2():
    print("\n" + "=" * 65)
    print("QUESTION 2: Pipeline ('fest_pipeline.py') & 'predict_attendance.py'")
    print("=" * 65)

    import fest_pipeline
    import predict_attendance

    print("[fest_pipeline.py]")
    fest_pipeline.main()
    print("\n[predict_attendance.py]")
    predict_attendance.main()


if __name__ == "__main__":
    df_fest = answer_q3()
    answer_q4(df_fest)
    answer_q1(df_fest)
    answer_q2()
