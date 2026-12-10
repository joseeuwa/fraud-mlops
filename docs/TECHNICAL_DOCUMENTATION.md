# Technical documentation

## Purpose
Flag suspicious transactions for human review, rather than automatically rejecting payment. Detecting a rare positive class requires precision, recall, F1, ROC-AUC and average precision; accuracy alone is misleading. Dataset: ULB Machine Learning Group's public, anonymized European credit card transactions (September 2013).

## Architecture
```mermaid
flowchart LR
    D[creditcard.csv] --> P[Schema / EDA / de-duplicate]
    P --> T[Train / validation / test]
    T --> X[XGBoost + random search]
    X --> G[Validation threshold + held-out gate]
    G --> A[Versioned model + metrics]
    A --> CI[GitHub Actions CI tests]
    CI --> C[Docker Compose staging]
    C --> API[FastAPI REST service]
    API --> M[Latency, counts, errors]
    N[New batches / labels] --> B[PSI and quality monitor]
    B --> R[Manual or scheduled retrain]
    R --> D
```

## Data and experiments

31 numerical columns, including Class (0 legitimate, 1 fraud), Time, Amount and anonymized V1 to V28 PCA features. No observed missing values. Remove exact duplicates (including label) before random splitting to avoid exact record overlap. No categorical encoding is required. Standardize Time/Amount and fit median imputation on training only. XGBoost is not scale-sensitive, but inclusion of the transform makes preprocessing explicit. Class weighting (train negatives / positives = 599.02) prioritizes rare fraud without duplicating synthetic instances.

Split sizes: training 198,608 (331 fraud), validation 42,559 (71 fraud), test 42,559 (71 fraud). Seed 42. Six parameter trials drawn using sklearn ParameterSampler. Model selected by validation average precision; threshold selected by maximum validation F1. Retain selected model without refitting, to keep threshold aligned. Test set is evaluated only after selection. Chosen settings: 250 trees, depth 5, learning rate 0.05, subsample 0.8, column sample 0.8. Threshold 0.8658268. Weighted model scores are not calibrated probabilities; do not interpret score 0.90 as a 90% chance of fraud.

Experiment tracking uses metrics.json with timestamped version, SHA-256 input digest, parameters, class counts, metrics, environment versions and timing; experiments.csv records all trials. Store model/evidence with Git and Actions artifacts. The joblib model includes preprocessing, classifier and threshold. It is unsafe to unpickle untrusted files; accept only trusted artifacts.

## Service contract
- GET /health: model loaded and model version.
- GET /docs: interactive OpenAPI docs.
- POST /predict: JSON object with a single features mapping containing all 30 named numeric fields. Null values are median imputed; missing, extra or nonfinite fields are rejected. Output: fraud_score, prediction (0/1), label, model_version, threshold.
- GET /metrics: prediction count, flagged count/rate, errors, mean latency. Counters in memory, single process, reset on restart; aggregate per replica with a monitoring system for production.

The model is read once at startup; inference uses the training transformations. API logs do not include feature values. In production add authenticated ingress, request rate limits, audit/security review and a secure registry. PCA source fields cannot be recomputed from raw merchant or card records because original transformations are not published.

## Container and automation
Python 3.12 slim container, fixed requirements, unprivileged app user and health check. Compose creates a bridge network. Nginx exposes loopback port 8000, routes requests to API replicas without host-port conflicts. Restart gateway after changing replica count to refresh upstream addresses. Containers restart unless stopped. Health and smoke tests exercise the service.

GitHub Actions tests each main push and pull request. Staging job runs only on main and depends on CI; deploys Compose, calls real endpoints and retains evidence. GitHub-hosted staging is ephemeral and is cleaned up even on failure. Optional local persistent deployment is via Compose with validated artifacts. No remote public endpoint exists until an authorized host is configured.

Weekly or manually triggered retraining pulls dataset from Kaggle, trains candidate, checks quality on held-out data, then tests and deploys only on success. Gates: precision >=0.70, recall >=0.75, F1 >=0.72, ROC-AUC >=0.90, AP >=0.65. For identical data digest and split seed, recall, F1 and AP may not regress by >0.03 vs checked-in baseline. For new data these absolute gates are only a starting point: compare incumbent and candidate on an independent current time-based holdout before production release. Schedule re-runs original benchmark unless dataset updated. Monitoring does not automatically upload confidential transactions.

## Maintenance
Evaluate fresh-batch feature drift against training quantile-bin distributions with population stability index (PSI), alert at >=0.25; missing fraction >0.05 alerts. With at least 20 confirmed positive labels, recall <0.75 or F1 <0.70 triggers performance alert. Small counts are unstable, and missing ground truth means drift is only an early warning, not proof of degradation. When an alert occurs, investigate data quality and then manually dispatch the retraining workflow, or allow the weekly scheduled run on authorized updated data. Candidate metrics are retained; rollback by restoring a previously validated model artifact and rebuilding Compose. For deployment beyond staging also add alert delivery, persistent centralized metrics and immutable model/image registry.

## Limitations
Historical two-day dataset and randomly stratified holdout do not simulate temporal/merchant drift; confidential PCA features constrain interpretability. 16 test fraud cases were missed, and 7 benign cases flagged; always require human review, uncertainty and risk-based threshold trade-offs. No external validity or production readiness claim. This project is an educational MLOps implementation.

## References
- ULB (Machine Learning Group). Credit Card Fraud Detection. https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- XGBoost documentation. Parameters. https://xgboost.readthedocs.io/en/stable/parameter.html
- GitHub Docs. Deployment environments. https://docs.github.com/en/actions/concepts/workflows-and-actions/deployment-environments
- Docker Docs. Compose. https://docs.docker.com/compose/
- FastAPI documentation. https://fastapi.tiangolo.com/
- Gift, N., & Deza, A. (2021). Practical MLOps: Operationalizing Machine Learning Models. O'Reilly Media.
