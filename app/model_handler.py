import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model_v1.joblib"
FEATURES_PATH = ROOT / "models" / "features.json"


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_features():
    with open(FEATURES_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def predict_default(input_data):
    ensure_model_loaded()
    feature_names = load_features()

    missing_features = [
        feature
        for feature in feature_names
        if feature not in input_data
    ]

    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")

    model = None
    feature_names = None


    def ensure_model_loaded():
        global model, feature_names

        if model is None:
            model = load_model()

        if feature_names is None:
            feature_names = load_features()

    data = pd.DataFrame(
        [input_data],
        columns=feature_names
    )

    prediction = int(model.predict(data)[0])
    probability = float(model.predict_proba(data)[0][1])

    return {
        "prediction": prediction,
        "probability": round(probability, 4),
    }
