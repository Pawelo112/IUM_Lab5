import argparse
import json
import math
import pickle
from pathlib import Path

import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

from config import get_config


def quality_gate_passed(accuracy, min_accuracy):
    """Sprawdzenie, czy model spelnia wymagany prog jakosci."""

    return accuracy >= min_accuracy


def evaluate_prepared_model(config, min_accuracy):
    """Ewaluacja modelu na przygotowanym zbiorze testowym."""

    if not math.isfinite(min_accuracy) or min_accuracy < 0:
        raise ValueError("Prog Accuracy musi byc skonczona liczba nieujemna.")

    prepared_path = config["MODEL_PATH"].parent / "prepared_data.joblib"
    model_path = config["MODEL_PATH"].parent.parent / "model.pkl"

    # Wczytanie danych z etapu Data prep
    prepared_data = joblib.load(prepared_path)

    X_test = prepared_data["X_test"]
    y_test = prepared_data["y_test"]

    # Ewaluacja dokladnie tego modelu, ktory bedzie archiwizowany
    model = pickle.loads(model_path.read_bytes())

    y_pred = model.predict(X_test)

    # Obliczenie metryk
    accuracy = float(accuracy_score(y_test, y_pred))

    precision = float(precision_score(y_test, y_pred, average="macro", zero_division=0))

    recall = float(recall_score(y_test, y_pred, average="macro", zero_division=0))

    f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    passed = quality_gate_passed(accuracy, min_accuracy)

    metrics = {
        "model_type": config["MODEL_TYPE"],
        "max_iter": model.named_steps["classifier"].max_iter,
        "random_seed": prepared_data["random_seed"],
        "test_size": prepared_data["test_size"],
        "test_samples": len(y_test),
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "min_accuracy": min_accuracy,
        "quality_gate_passed": passed,
    }

    # Zapis metryk w formacie JSON
    metrics_path = Path(model_path.parent / "metrics.json")

    metrics_path.write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8",
    )

    # Zachowanie raportu tekstowego z poprzednich laboratoriów
    report_path = config["RESULTS_PATH"]
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report = classification_report(y_test, y_pred, zero_division=0)

    report_text = (
        "RAPORT EWALUACJI MODELU\n"
        f"Accuracy: {accuracy:.4f}\n"
        f"Precision macro: {precision:.4f}\n"
        f"Recall macro: {recall:.4f}\n"
        f"F1 macro: {f1:.4f}\n"
        f"Minimalna Accuracy: {min_accuracy:.4f}\n"
        f"Quality gate passed: {passed}\n\n"
        f"{report}"
    )

    report_path.write_text(report_text, encoding="utf-8")

    print("MODEL EVALUATION")
    print(report_text)
    print(f"Metryki zapisano: {metrics_path}")
    print(f"Raport zapisano: {report_path}")

    if passed:
        print("QUALITY GATE: PASSED")
    else:
        print(f"QUALITY GATE: FAILED - Accuracy {accuracy:.4f} < {min_accuracy:.4f}")

    return passed


def main():
    parser = argparse.ArgumentParser(
        description="Ewaluacja modelu ML z kontrola progu jakosci."
    )

    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=0.90,
        help="Minimalna wymagana wartosc Accuracy.",
    )

    args = parser.parse_args()

    passed = evaluate_prepared_model(
        get_config(),
        args.min_accuracy,
    )

    # Kod 0 oznacza sukces, kod 1 oznacza niespelnienie progu
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
