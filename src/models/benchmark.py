import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import onnxruntime as ort

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)

from train_neural_network import CreditNet


ROOT = Path(__file__).resolve().parents[2]

TARGET = "default.payment.next.month"

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

# Загружаем тестовую выборку
test_df = pd.read_csv(
    ROOT / "data/processed/test.csv"
)

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET].to_numpy()

# Загружаем модели
rf_model = joblib.load(
    MODEL_DIR / "model_v1.joblib"
)

scaler = joblib.load(
    MODEL_DIR / "neural_network_scaler.joblib"
)

features = json.load(
    open(MODEL_DIR / "features.json", encoding="utf-8")
)

X_test = X_test[features]

X_scaled = scaler.transform(X_test).astype(np.float32)

# PyTorch
nn_model = CreditNet(len(features))

nn_model.load_state_dict(
    torch.load(
        MODEL_DIR / "neural_network.pth",
        map_location="cpu",
        weights_only=True
    )
)

nn_model.eval()

X_tensor = torch.tensor(X_scaled)

with torch.no_grad():
    torch_prob = torch.sigmoid(
        nn_model(X_tensor)
    ).numpy().ravel()

# ONNX Runtime
session = ort.InferenceSession(
    str(MODEL_DIR / "neural_network.onnx"),
    providers=["CPUExecutionProvider"]
)

onnx_input = session.get_inputs()[0].name

onnx_logits = session.run(
    None,
    {onnx_input: X_scaled}
)[0]

onnx_prob = 1 / (1 + np.exp(-onnx_logits.ravel()))

# Random Forest
rf_prob = rf_model.predict_proba(X_test)[:, 1]

# Порог нейросети выбирался на validation
with open(
    REPORT_DIR / "neural_network_metrics.json",
    encoding="utf-8"
) as f:
    nn_metrics = json.load(f)

nn_threshold = nn_metrics["threshold"]

# Формируем метрики
def calculate_metrics(probabilities, threshold=0.5):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "f1": round(
            f1_score(y_test, predictions), 4
        ),
        "precision": round(
            precision_score(y_test, predictions), 4
        ),
        "recall": round(
            recall_score(y_test, predictions), 4
        ),
        "roc_auc": round(
            roc_auc_score(y_test, probabilities), 4
        )
    }


# Измеряем задержку одного предсказания
def benchmark_inference(predict, iterations=500):

    for _ in range(20):
        predict()

    times = []

    for _ in range(iterations):
        start = time.perf_counter()
        predict()
        times.append(time.perf_counter() - start)

    return round(
        np.median(times) * 1000, 4
    )


rf_latency = benchmark_inference(
    lambda: rf_model.predict_proba(X_test.iloc[:1])
)

torch_latency = benchmark_inference(
    lambda: nn_model(
        torch.tensor(X_scaled[:1])
    )
)

onnx_latency = benchmark_inference(
    lambda: session.run(
        None,
        {onnx_input: X_scaled[:1]}
    )
)

# Проверяем совпадение PyTorch и ONNX
max_difference = float(
    np.max(np.abs(torch_prob - onnx_prob))
)

results = {
    "RandomForest": {
        **calculate_metrics(rf_prob),
        "latency_ms": rf_latency,
        "model_size_mb": round(
            (MODEL_DIR / "model_v1.joblib").stat().st_size
            / (1024 ** 2), 4
        )
    },
    "NeuralNetwork_PyTorch": {
        **calculate_metrics(torch_prob, nn_threshold),
        "latency_ms": torch_latency,
        "model_size_mb": round(
            (MODEL_DIR / "neural_network.pth").stat().st_size
            / (1024 ** 2), 4
        )
    },
    "NeuralNetwork_ONNX": {
        **calculate_metrics(onnx_prob, nn_threshold),
        "latency_ms": onnx_latency,
        "model_size_mb": round(
            (MODEL_DIR / "neural_network.onnx").stat().st_size
            / (1024 ** 2), 4
        )
    },
    "onnx_max_probability_difference": max_difference
}

with open(
    REPORT_DIR / "benchmark.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(results, f, indent=4)

print("\nBENCHMARK RESULTS")

for name, metrics in results.items():
    print(f"\n{name}:")
    print(metrics)

print("\nBenchmark saved to reports/benchmark.json")