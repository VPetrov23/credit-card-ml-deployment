from pathlib import Path

import pandas as pd

from src.data.validate_data import validate_dataframe


DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data/raw/UCI_Credit_Card.csv"
)


def test_valid_data():
    df = pd.read_csv(DATA_PATH)
    assert validate_dataframe(df) is True


def test_invalid_target():
    df = pd.read_csv(DATA_PATH)
    df.loc[0, "default.payment.next.month"] = 2

    assert validate_dataframe(df) is False


def test_missing_values():
    df = pd.read_csv(DATA_PATH)
    df.loc[0, "AGE"] = None

    assert validate_dataframe(df) is False
