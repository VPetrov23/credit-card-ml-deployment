import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Настройки
RANDOM_STATE = 42
EPOCHS = 30
BATCH_SIZE = 256
LEARNING_RATE = 0.001

TARGET = "default.payment.next.month"

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data/processed/train.csv"
TEST_PATH = ROOT / "data/processed/test.csv"

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


# Архитектура нейросети
class CreditNet(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


def main():

    print("Loading data...")

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X = train_df.drop(columns=[TARGET])
    y = train_df[TARGET]

    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]

    # Разделение на обучение и валидацию
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Масштабирование признаков
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # Преобразование в Tensor
    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

    y_train = torch.tensor(
        y_train.to_numpy(),
        dtype=torch.float32
    ).view(-1, 1)

    y_val_np = y_val.to_numpy()
    y_test_np = y_test.to_numpy()

    y_train_np = y_train.numpy()

    # Учет дисбаланса классов
    positives = y_train_np.sum()
    negatives = len(y_train_np) - positives

    pos_weight = torch.tensor(
        [negatives / positives],
        dtype=torch.float32
    )

    # Инициализация модели
    model = CreditNet(X_train.shape[1])

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Обучение
    print("\nTraining neural network...")

    start_time = time.perf_counter()

    for epoch in range(EPOCHS):

        model.train()

        indices = torch.randperm(len(X_train))

        total_loss = 0

        for i in range(0, len(X_train), BATCH_SIZE):

            batch_indices = indices[i:i + BATCH_SIZE]

            batch_X = X_train[batch_indices]
            batch_y = y_train[batch_indices]

            optimizer.zero_grad()

            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # Проверка на валидационной выборке
        model.eval()

        with torch.no_grad():
            val_logits = model(X_val)
            val_loss = nn.BCEWithLogitsLoss(
                pos_weight=pos_weight
            )(val_logits, torch.tensor(
                y_val_np, dtype=torch.float32
            ).view(-1, 1)).item()

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {total_loss / len(indices) * BATCH_SIZE:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

    training_time = time.perf_counter() - start_time

    # Подбор порога на validation
    model.eval()

    with torch.no_grad():
        val_probabilities = torch.sigmoid(
            model(X_val)
        ).numpy().ravel()

    thresholds = np.arange(0.20, 0.61, 0.01)

    best_threshold = max(
        thresholds,
        key=lambda threshold: f1_score(
            y_val_np,
            (val_probabilities >= threshold).astype(int)
        )
    )

    # Оценка на тестовой выборке
    with torch.no_grad():
        test_logits = model(X_test_tensor)
        test_probabilities = torch.sigmoid(
            test_logits
        ).numpy().ravel()

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    metrics = {
        "f1": round(
            f1_score(y_test_np, test_predictions), 4
        ),
        "precision": round(
            precision_score(y_test_np, test_predictions), 4
        ),
        "recall": round(
            recall_score(y_test_np, test_predictions), 4
        ),
        "roc_auc": round(
            roc_auc_score(y_test_np, test_probabilities), 4
        ),
        "threshold": round(float(best_threshold), 2),
        "training_time_seconds": round(training_time, 3)
    }

    # Сохранение модели и scaler
    torch.save(
        model.state_dict(),
        MODEL_DIR / "neural_network.pth"
    )

    joblib.dump(
        scaler,
        MODEL_DIR / "neural_network_scaler.joblib"
    )

    # Сохранение метрик
    with open(
        REPORT_DIR / "neural_network_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    # Экспорт в ONNX
    model.eval()

    dummy_input = torch.randn(1, X_train.shape[1])

    torch.onnx.export(
        model,
        dummy_input,
        MODEL_DIR / "neural_network.onnx",
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={
            "features": {0: "batch_size"},
            "logits": {0: "batch_size"}
        },
        opset_version=17,
        dynamo=False
    )

    print("\nTraining completed!")
    print("Metrics:", metrics)
    print("Model saved:", MODEL_DIR / "neural_network.pth")
    print("ONNX saved:", MODEL_DIR / "neural_network.onnx")


if __name__ == "__main__":
    main()
