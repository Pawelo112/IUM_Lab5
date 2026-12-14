import joblib
import numpy as np
from pandas.api.types import is_numeric_dtype

from config import get_config
from data_prep import load_data, split_data


def prepare_data(config):
    """Przygotowanie i zapis danych dla kolejnych etapow ML."""

    # Wczytanie danych z dotychczasowego zbioru Wine
    df = load_data(config["DATA_PATH"])

    # Kontrola poprawnosci danych
    if df.isna().any().any():
        raise ValueError("Zbior zawiera brakujace wartosci.")

    if not all(is_numeric_dtype(df[column]) for column in df.columns):
        raise ValueError("Zbior zawiera dane nienumeryczne.")

    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("Zbior zawiera wartosci nieskonczone.")

    # Podzial danych wykonywany tylko raz
    X_train, X_test, y_train, y_test = split_data(
        df,
        test_size=config["TEST_SIZE"],
        seed=config["RANDOM_SEED"],
    )

    # Zapis przygotowanego podzialu
    output_path = config["MODEL_PATH"].parent / "prepared_data.joblib"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    prepared_data = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "random_seed": config["RANDOM_SEED"],
        "test_size": config["TEST_SIZE"],
    }

    joblib.dump(prepared_data, output_path)

    print("DATA PREPARATION")
    print(f"Liczba obserwacji: {len(df)}")
    print(f"Liczba cech: {X_train.shape[1]}")
    print(f"Liczba klas: {df['target'].nunique()}")
    print(f"Brakujace wartosci: {df.isna().sum().sum()}")
    print(f"Zbior treningowy: {X_train.shape}")
    print(f"Zbior testowy: {X_test.shape}")
    print(f"Random seed: {config['RANDOM_SEED']}")
    print(f"Przygotowane dane zapisano: {output_path}")

    return output_path


if __name__ == "__main__":
    prepare_data(get_config())
