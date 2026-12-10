# Credit Card Fraud Detection | End-to-End MLOps

Willis College — Data Analytics & AI final project, December 2026.

A reproducible binary classifier that flags suspicious credit card transactions using XGBoost, class weighting, validation-selected threshold, FastAPI, Docker Compose, GitHub Actions and drift monitoring. This is an educational staging prototype, not a payment authorization system.

## Quick start (no training or cloud account required)

The trained model is included in `artifacts/model.joblib`. Install Python 3.12 and open a terminal in this project folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn src.api:app --port 8000
```

On Linux/macOS use `python3.12 -m venv .venv` and `.venv/bin/python` instead. Open http://127.0.0.1:8000/docs. Expand **POST /predict**, click **Try it out**, paste the full JSON from `artifacts/example_fraud.json`, then **Execute**. See `docs/USER_GUIDE.md` for screenshots to capture.

In another PowerShell window run:

```powershell
.\.venv\Scripts\python.exe scripts/smoke.py
```

Stop the native server with Ctrl+C before Docker uses the same port.

## Train from the original data

Download [Kaggle ULB creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and extract `creditcard.csv` into `data/`. The original file is not included in Git because of its size and distribution considerations.

```powershell
.\.venv\Scripts\python.exe -m src.train --data data/creditcard.csv --jobs 4
.\.venv\Scripts\python.exe -m src.gate artifacts/metrics.json
.\.venv\Scripts\python.exe -m pytest -q
```

The pipeline validates schema, removes exact duplicate rows, performs stratified 70/15/15 splitting, fits median imputation and scaling on train data only, randomly searches six XGBoost parameter combinations on validation average precision, chooses a threshold maximizing validation F1, evaluates the untouched test set, and saves the fitted model, experiment history, metrics and charts.

## Actual benchmark

Original: 284,807 rows; 492 fraud (0.1727%). Exact duplicate rows removed: 1,081. Held-out test (42,559 rows; 71 fraud): precision 0.8871, recall 0.7746, F1 0.8271, ROC-AUC 0.9647, average precision 0.7996. TN=42,481, FP=7, FN=16, TP=55. See `artifacts/metrics.json`.

## Containerized deployment

Install and start Docker Desktop (Linux containers). From this folder:

```powershell
docker compose up -d --build --wait
docker compose ps
.\.venv\Scripts\python.exe scripts/smoke.py
docker compose up -d --scale api=2
docker compose restart gateway
docker compose ps
docker compose logs
docker compose down
```

API endpoint: http://127.0.0.1:8000/predict (POST), Swagger UI at /docs. Gateway binds to loopback for safe local staging. To make the endpoint publicly reachable, deploy to an authorized host with authentication, TLS and restricted ingress; this is not configured by default.

## GitHub Actions

The workflow `.github/workflows/mlops.yml` runs validation on pushes and pull requests, and after a successful main-branch CI run deploys and tests an isolated Docker Compose staging environment on GitHub's runner. It archives the model/metrics and staging evidence. The runner is temporary: for a lasting endpoint run Compose locally or on an approved staging host. No paid cloud account is required for local use.

Weekly schedules (Monday 09:00 UTC) and manual **Run workflow** with retrain checked pull the original or configured Kaggle dataset, train a candidate, apply a gate, run API tests and deploy the candidate into staging. A static benchmark is not new production data; update the configured dataset only with authorized, schema-compatible labeled data. If Kaggle requires login, add `KAGGLE_API_TOKEN` as an Actions secret. Do not commit credentials. Download the latest successful validated-model artifact to retain a candidate across sessions; use it to rebuild local staging. Failed gates prevent promotion.

## Monitoring

```powershell
.\.venv\Scripts\python.exe -m src.monitor --data data/creditcard.csv --out artifacts/monitoring.json
```

For a true operational check substitute a fresh transaction batch with the same features and optional confirmed Class labels. GET /metrics exposes process-local counts, fraud flag rate, errors and latency (resets on restart, not aggregated across replicas). PSI, missing rates, and confirmed-label metrics provide offline drift and quality alerts. See technical documentation.

## Contents

- `src/`: reusable train, API, gate and monitor scripts
- `artifacts/`: fitted pipeline, metrics, trial CSV, EDA/evaluation charts, sample requests, drift baseline
- `tests/`: six automated validation/monitoring tests
- `scripts/`: live smoke test and Kaggle acquisition
- `Dockerfile`, `compose.yaml`, `nginx.conf`: container and network configuration
- `.github/workflows/mlops.yml`: CI, staging CD and retraining
- `docs/`: technical documentation, detailed user guide, final report and execution evidence

## Status

Training, six automated tests, quality gate and native live HTTP smoke tests were executed successfully on December 10, 2026. Docker and GitHub Actions workflows are configured but not executed in the authoring environment. Publish the Git repository and run the workflow/Compose to complete remote deployment evidence.
