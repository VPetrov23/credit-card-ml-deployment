from flask import Flask, request, jsonify, Response
from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST
)
import time

from model_handler import predict_default

app = Flask(__name__)

# Количество HTTP-запросов
REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"]
)

# Время обработки HTTP-запросов
REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency",
    ["endpoint"]
)

# Количество предсказаний
PREDICTION_COUNT = Counter(
    "predictions_total",
    "Total predictions",
    ["prediction"]
)

# Количество ошибок предсказания
PREDICTION_ERRORS = Counter(
    "prediction_errors_total",
    "Total prediction errors"
)


@app.before_request
def start_timer():
    request.start_time = time.perf_counter()


@app.after_request
def record_metrics(response):
    endpoint = request.endpoint or "unknown"

    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=endpoint,
        status=str(response.status_code)
    ).inc()

    if endpoint != "metrics":
        duration = time.perf_counter() - request.start_time

        REQUEST_LATENCY.labels(
            endpoint=endpoint
        ).observe(duration)

    return response


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "service": "credit-card-default-prediction",
        "model_version": "v1"
    }), 200


@app.route("/metrics", methods=["GET"])
def metrics():
    return Response(
        generate_latest(),
        mimetype=CONTENT_TYPE_LATEST
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = request.get_json(silent=True)

        if input_data is None:
            return jsonify({
                "error": "Request body must be JSON"
            }), 400

        result = predict_default(input_data)

        PREDICTION_COUNT.labels(
            prediction=str(result["prediction"])
        ).inc()

        return jsonify(result), 200

    except ValueError as error:
        PREDICTION_ERRORS.inc()

        return jsonify({
            "error": str(error)
        }), 400

    except Exception as error:
        PREDICTION_ERRORS.inc()

        return jsonify({
            "error": str(error)
        }), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
