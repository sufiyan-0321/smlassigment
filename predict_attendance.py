import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_model(filepath=None):
    if filepath is None:
        filepath = os.path.join(BASE_DIR, "fest_model.json")
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_student(model_data, distance_km, reg_days):
    feature_values = {
        "hostel_distance_km": distance_km,
        "reg_days_before": reg_days,
    }
    val = feature_values[model_data["feature"]]
    threshold = model_data["threshold"]
    direction = model_data["direction"]

    if direction == "<=":
        return 1 if val <= threshold else 0
    return 1 if val >= threshold else 0


def main():
    model_data = load_model()
    print(
        f"  Loaded model -> feature: {model_data['feature']}, "
        f"rule: x {model_data['direction']} {model_data['threshold']:.4f}, "
        f"test_accuracy: {model_data['test_accuracy'] * 100:.2f}%"
    )

    students = [
        (2, 3),
        (7, 10),
        (12, 25),
    ]

    for idx, (km, days) in enumerate(students, start=1):
        pred = predict_student(model_data, km, days)
        status = "Attended (1)" if pred == 1 else "Not Attended (0)"
        print(f"  Student {idx} ({km} km, {days} days) -> {status}")


if __name__ == "__main__":
    main()
