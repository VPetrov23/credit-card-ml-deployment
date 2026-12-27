import json
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# Корневая директория проекта
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.validate_data import validate_dataframe

DATA_PATH = ROOT / "data/raw/UCI_Credit_Card.csv"
MODEL_PATH = ROOT / "models/model_v1.joblib"
FEATURES_PATH = ROOT / "models/features.json"
METRICS_PATH = ROOT / "reports/metrics_v1.json"

TARGET_COL = "default.payment.next.month"

# Настройки MLflow
MLFLOW_TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT = "credit-card-default-prediction"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT)


# Загрузка датасета
def load_data(path):
    return pd.read_csv(path)


# Предобработка данных
def preprocessing(df):
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])
    return df


# Обучение модели и логирование эксперимента в MLflow
def train_model(df):
    df = preprocessing(df)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model_params = {
        "n_estimators": 200,
        "max_depth": 8,
        "random_state": 42,
        "class_weight": "balanced",
        "n_jobs": -1,
    }

    model = RandomForestClassifier(**model_params)

    with mlflow.start_run(run_name="random_forest_baseline"):
        # Параметры эксперимента
        mlflow.log_params(
            {
                "model_type": "RandomForestClassifier",
                **model_params,
                "test_size": 0.2,
                "stratify": True,
                "dataset_rows": len(df),
                "dataset_features": X.shape[1],
            }
        )

        # Обучение
        model.fit(X_train, y_train)

        # Оценка качества
        y_pred = model.predict(X_valid)
        y_proba = model.predict_proba(X_valid)[:, 1]

        metrics = {
            "f1": round(f1_score(y_valid, y_pred), 4),
            "precision": round(precision_score(y_valid, y_pred), 4),
            "recall": round(recall_score(y_valid, y_pred), 4),
            "roc_auc": round(roc_auc_score(y_valid, y_proba), 4),
        }

        # Метрики и артефакты в MLflow
        mlflow.log_metrics(metrics)
        feature_names = list(X.columns)
        mlflow.log_dict(
            {"features": feature_names},
            "features.json",
        )
        mlflow.sklearn.log_model(
            sk_model=model,
            name="random_forest_model",
            serialization_format="skops",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        print(f"MLflow Run ID: {mlflow.active_run().info.run_id}")

    return model, metrics, feature_names


# Сохранение результатов для Flask API и DVC
def save_model(model, metrics, feature_names):
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    with open(FEATURES_PATH, "w", encoding="utf-8") as file:
        json.dump(feature_names, file, indent=2)

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


def main():
    print("Loading data...")
    df = load_data(DATA_PATH)

    # Проверка качества данных перед обучением
    print("\nValidating data with Great Expectations...")

    if not validate_dataframe(df):
        raise ValueError(
            "Data validation failed. Model training aborted."
        )

    print("Data validation passed!")

    # Обучение и логирование эксперимента
    print("\nTraining Random Forest...")
    model, metrics, feature_names = train_model(df)

    # Сохранение файлов, используемых сервисом и DVC
    save_model(model, metrics, feature_names)

    print("\nTraining completed!")
    print("Model saved to:", MODEL_PATH)
    print("Features saved to:", FEATURES_PATH)
    print("Metrics saved to:", METRICS_PATH)
    print("MLflow tracking URI:", MLFLOW_TRACKING_URI)
    print("Metrics:", metrics)


if __name__ == "__main__":
    main()
