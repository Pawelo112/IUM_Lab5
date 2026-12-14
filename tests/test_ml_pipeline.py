from pathlib import Path

import joblib
import pytest

from evaluate_prepared import quality_gate_passed
from prepare_data import prepare_data


def test_prepared_data_split(tmp_path):
    """Sprawdzenie przygotowania i zapisu danych Wine."""

    config = {
        "DATA_PATH": Path(__file__).resolve().parents[1] / "data" / "wine.csv",
        "MODEL_PATH": tmp_path / "models" / "wine_model.joblib",
        "TEST_SIZE": 0.2,
        "RANDOM_SEED": 42,
    }

    prepared_path = prepare_data(config)

    assert prepared_path.is_file()

    prepared_data = joblib.load(prepared_path)

    assert prepared_data["X_train"].shape == (142, 13)
    assert prepared_data["X_test"].shape == (36, 13)
    assert len(prepared_data["y_train"]) == 142
    assert len(prepared_data["y_test"]) == 36


@pytest.mark.parametrize(
    ("accuracy", "min_accuracy", "expected"),
    [
        (0.95, 0.90, True),
        (0.90, 0.90, True),
        (0.85, 0.90, False),
        (1.00, 1.01, False),
    ],
)
def test_quality_gate(accuracy, min_accuracy, expected):
    """Sprawdzenie zachowania progu jakosci."""

    assert quality_gate_passed(accuracy, min_accuracy) == expected
