import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import api


@pytest.fixture
def client():
    api.app.config["TESTING"] = True

    with api.app.test_client() as client:
        yield client


def load_request():
    with open(ROOT / "request.json", encoding="utf-8") as file:
        return json.load(file)


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.get_json()

    assert data["status"] == "ok"
    assert data["service"] == "credit-card-default-prediction"
    assert data["model_version"] == "v1"


def test_predict_success(client, monkeypatch):
    def mock_predict(input_data):
        return {
            "prediction": 1,
            "probability": 0.7898
        }

    monkeypatch.setattr(api, "predict_default", mock_predict)

    response = client.post(
        "/predict",
        json=load_request()
    )

    assert response.status_code == 200

    data = response.get_json()

    assert data["prediction"] == 1
    assert data["probability"] == 0.7898


def test_predict_missing_features(client, monkeypatch):
    def mock_predict(input_data):
        raise ValueError("Missing features: ['AGE']")

    monkeypatch.setattr(api, "predict_default", mock_predict)

    response = client.post(
        "/predict",
        json={"LIMIT_BAL": 20000}
    )

    assert response.status_code == 400
    assert "error" in response.get_json()


def test_predict_without_json(client):
    response = client.post(
        "/predict",
        data="invalid request",
        content_type="text/plain"
    )

    assert response.status_code == 400
    assert "error" in response.get_json()