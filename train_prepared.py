import pickle
import time
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import get_config


def train_prepared_model(config):
    """Trening modelu na wczesniej przygotowanych danych."""

    prepared_path = config["MODEL_PATH"].parent / "prepared_data.joblib"

    if not prepared_path.is_file():
        raise FileNotFoundError(f"Brak przygotowanych danych: {prepared_path}")

    max_iter = config["MAX_ITER"]

    if max_iter <= 0:
        raise ValueError("MAX_ITER musi byc dodatnia liczba calkowita.")

    # Wczytanie danych przygotowanych w poprzednim etapie
    prepared_data = joblib.load(prepared_path)

    X_train = prepared_data["X_train"]
    y_train = prepared_data["y_train"]

    # Ten sam klasyfikator co w poprzednich laboratoriach
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=max_iter,
                    random_state=config["RANDOM_SEED"],
                    solver="lbfgs",
                ),
            ),
        ]
    )

    print("MODEL TRAINING")
    print(f"Model: {config['MODEL_TYPE']}")
    print(f"MAX_ITER: {max_iter}")
    print(f"Zbior treningowy: {X_train.shape}")

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    # Zachowanie dotychczasowego formatu joblib
    model_path = config["MODEL_PATH"]
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)

    # Model wymagany w instrukcji laboratorium
    pickle_path = model_path.parent.parent / "model.pkl"
    pickle_path.write_bytes(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))

    # Kontrola istnienia wygenerowanego pliku
    if not Path(pickle_path).is_file():
        raise RuntimeError("Nie udalo sie zapisac model.pkl.")

    actual_iterations = model.named_steps["classifier"].n_iter_.tolist()

    print(f"Czas treningu: {training_time:.4f} s")
    print(f"Rzeczywista liczba iteracji: {actual_iterations}")
    print(f"Model joblib zapisano: {model_path}")
    print(f"Model pickle zapisano: {pickle_path}")
    print(f"Rozmiar model.pkl: {pickle_path.stat().st_size} B")
    print("Trening zakonczony poprawnie.")

    return model


if __name__ == "__main__":
    train_prepared_model(get_config())
