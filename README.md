# **Разработка и внедрение сервиса прогнозирования дефолта по кредитным картам с контейнеризацией и A/B-тестированием**


## **Описание проекта**

В рамках проекта разработан и внедрён сервис машинного обучения для прогнозирования вероятности дефолта по кредитным картам.

Цель проекта — построение полного цикла разработки и эксплуатации ML-модели: от подготовки данных и обучения до контейнеризации, развёртывания, тестирования и мониторинга.


Сервис включает:

- обучение модели RandomForestClassifier  и нейронной сети PyTorch;

- Автоматическая проверка качества входных данных с помощью Great Expectations

- Экспорт нейронной сети в формат ONNX для ускорения инференса.

- Flask API с эндпоинтами `/health` и `/predict`;

- Docker-контейнеризацию;

- Оркестрация приложения с помощью Kubernetes;

- Мониторинг сервиса с использованием Prometheus и Grafana.

- Автоматизированное тестирование API с помощью pytest;

- CI/CD на базе GitHub Actions;

- Отслеживание экспериментов, метрик и моделей с помощью MLflow.

- Версионирование данных с помощью DVC;

---

## **Структура проекта**

```
credit-card-ml-deployment/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── app/
│   ├── api.py
│   └── model_handler.py
│
├── data/
│   ├── raw/
│   │   ├── UCI_Credit_Card.csv.dvc
│   │   └── .gitignore
│   └── processed/
│
├── docker/
│   └── Dockerfile
│
├── kubernetes/
│
├── monitoring/
│   ├── grafana-deployment.yaml
│   ├── grafana-service.yaml
│   ├── prometheus-config.yaml
│   ├── prometheus-deployment.yaml
│   └── prometheus-service.yaml
│
├── models/
│   ├── .gitignore
│   ├── model_v1.joblib
│   ├── features.json
│   ├── neural_network.onnx
│   └── neural_network.pth
│
├── reports/
│   ├── .gitignore
│   ├── metrics_v1.json
│   ├── benchmark.json
│   └── neural_network_metrics.json
│
├── screenshots/
│
├── src/
│   ├── data/
│   │   └── validate_data.py
│   └── models/
│       ├── train_model.py
│       ├── train_neural_network.py
│       └── benchmark.py
│
├── tests/
│   ├── test_api.py
│   └── test_data_validation.py
│
├── .dvc/
├── dvc.yaml
├── dvc.lock
├── docker-compose.yml
├── ab_test_plan.md
├── request.json
├── requirements.txt
└── README.md
```

---

## **Используемые технологии**


Python 3.12

Pandas, NumPy

Scikit-learn

PyTorch

ONNX

API

Flask

Docker

Kubernetes

Prometheus, Grafana

Pytest

CI/CD

GitHub Actions

DVC

MLflow

Git, GitHub


### **Обучение модели**

Для решения задачи использовался датасет Default of Credit Card Clients.

Были реализованы и сравнены три варианта инференса:

Random Forest — классическая модель машинного обучения.

Neural Network (PyTorch) — нейронная сеть.

Neural Network (ONNX) — оптимизированная версия нейронной сети.

Для основной модели Random Forest получены следующие метрики:

F1 - 0.5424

Precision - 0.5069

Recall - 0.5833

ROC-AUC - 0.7735

## **Запуск локально**

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.\.venv\Scripts\activate
pip install -r requirements.txt
python app/api.py
```

Установка зависимостей:

```bash
pip install -r requirements.txt
```

Запуск API:

```bash
python app/api.py
```

По умолчанию сервис доступен на порту 5000.

## **Обучение моделей**

```bash
python src/models/train_model.py
```

```bash
python src/models/train_neural_network.py
```

## API

### GET /health

Проверка работоспособности сервиса

Пример запроса:
```bash
curl.exe http://127.0.0.1:5000/health
```

Пример ответа:
```json
{
  "model_version": "v1",
  "service": "credit-card-default-prediction",
  "status": "ok"
}
```

### POST /predict

Пример запроса:
```bash
curl.exe -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d "@request.json"
```


Пример ответа:
```json
{"prediction":1,"probability":0.7898}
```

### GET /metrics

Получение метрик работы приложения в формате Prometheus.

```bash
curl.exe http://127.0.0.1:5000/metrics
```

Собираются метрики HTTP-запросов, времени ответа, количества предсказаний и ошибок.

---

## **Docker**

Сборка:

```bash
docker build -f docker/Dockerfile -t credit-card-default-service:v2 .
```

Запуск:

```bash
docker run -p 5000:5000 credit-card-default-service:v2
```

## **Развёртывание в Kubernetes**

Для оркестрации контейнеризированного приложения используется Kubernetes.

Реализованы:

Deployment для управления экземплярами приложения.

Service типа NodePort для предоставления доступа к API.

Readiness Probe для проверки готовности приложения.

Liveness Probe для контроля работоспособности контейнера.

Ограничения и запросы вычислительных ресурсов CPU и RAM.

Применение конфигураций:

kubectl apply -f kubernetes/deployment.yaml
kubectl apply -f kubernetes/service.yaml

Проверка состояния:

kubectl get deployments
kubectl get pods
kubectl get services

Для локального доступа к API:

kubectl port-forward service/credit-card-service 5001:5000

После этого API доступен по адресу http://localhost:5001.

## **Мониторинг: Prometheus и Grafana**

Для мониторинга приложения реализована связка Prometheus и Grafana.

Prometheus собирает метрики с API через эндпоинт /metrics.

Grafana используется для визуализации состояния сервиса.

В мониторинг включены:

Общее количество предсказаний.

Количество ошибок.

Среднее время обработки запросов.

Количество HTTP-запросов в секунду.

Доступность сервиса.

Развёртывание компонентов:

kubectl apply -f monitoring/prometheus-config.yaml

kubectl apply -f monitoring/prometheus-deployment.yaml

kubectl apply -f monitoring/prometheus-service.yaml



kubectl apply -f monitoring/grafana-deployment.yaml

kubectl apply -f monitoring/grafana-service.yaml

Проверка:

kubectl get pods -n monitoring

kubectl get services -n monitoring

Для доступа к Prometheus:

kubectl port-forward service/prometheus 9090:9090 -n monitoring

Адрес: http://localhost:9090.

Для доступа к Grafana:

kubectl port-forward service/grafana 3000:3000 -n monitoring

Адрес: http://localhost:3000.

В Grafana настроен источник данных Prometheus и создан дашборд Credit Scoring Monitoring.


## **Тестирование и CI/CD**


Для проверки API реализованы автоматизированные тесты на pytest.

Покрываются следующие сценарии:

Успешная проверка доступности сервиса.

Успешное получение предсказания.

Обработка запроса с отсутствующими признаками.

Обработка запроса без JSON-тела.

Запуск тестов:

python -m pytest tests/ -v

Текущий результат: 7 тестов пройдены успешно.

Для автоматизации проверки проекта используется GitHub Actions.

Pipeline включает два последовательных этапа:

test — установка зависимостей и запуск автоматизированных тестов.

docker-build — сборка Docker-образа после успешного прохождения тестирования.

Workflow запускается при push и pull request в ветку main.

## **Отслеживание экспериментов: MLflow**

Для отслеживания экспериментов используется MLflow.

В процессе обучения сохраняются:

- Гиперпараметры модели.

- Метрики качества.

- Список используемых признаков.

- Обученная модель и связанные артефакты.

- Для хранения информации об экспериментах используется SQLite.

- Запуск интерфейса MLflow:

mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001

Интерфейс доступен по адресу:

http://127.0.0.1:5001

## **Версионирование данных**


Для контроля версий датасета используется DVC.

Исходные данные находятся в data/raw/, а файл .dvc позволяет отслеживать версию датасета средствами Git и DVC.

Это обеспечивает возможность воспроизведения экспериментов с использованием соответствующей версии данных.
