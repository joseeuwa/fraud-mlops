# User guide and submission walkthrough (Windows)

## 1. Extract and open
Download the project ZIP and choose Extract All. Open the extracted fraud-mlops folder in VS Code. Verify .github/workflows/mlops.yml, artifacts/model.joblib, Dockerfile and compose.yaml exist. The folder is already an initialized Git repository; enable hidden files if you want to see .git.

## 2. Run the trained model locally
Install Python 3.12 from python.org if absent. In VS Code, Terminal > New Terminal:
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```
If py is not found, install the Python launcher or use Python 3.12's full executable path. Capture **Figure 1 – automated pytest results**.

Open http://127.0.0.1:8000/docs in Edge. Expand POST /predict, click Try it out, and paste the full JSON from artifacts/example_fraud.json; click Execute. A successful result has HTTP 200 and prediction 1. Repeat with example_legitimate.json for prediction 0. example_missed_fraud.json demonstrates a real false negative; do not present the two chosen correct examples as overall accuracy. Capture **Figure 2 – Swagger API prediction**. Visit /health and /metrics to capture **Figure 3 – health and monitoring**.

## 3. Reproduce training (optional; model included)
Copy creditcard.csv (your original 144 MB dataset) into data/. It can also be downloaded from the Kaggle link in README. Do not upload it to GitHub. Stop native API with Ctrl+C before starting a replacement server.
```powershell
.\.venv\Scripts\python.exe -m src.train --data data/creditcard.csv
.\.venv\Scripts\python.exe -m src.gate artifacts/metrics.json
```
Inspect artifacts/eda.png, evaluation.png, experiments.csv and metrics.json. Actual original results are already in the supplied report. Retraining may update the timestamp and small numerical differences can occur.

## 4. Publish the Git repository
1. Launch GitHub Desktop. Sign in with your existing GitHub account.
2. File > Add local repository; select the extracted fraud-mlops directory (not its parent).
3. If asked to identify yourself, enter your own GitHub account name and email. Review contents; data/creditcard.csv should NOT be tracked. The project has an initial commit.
4. Choose Publish repository. Name: fraud-mlops (or another unique name). Keep private unless your instructor requires public access; if private, grant instructor access separately. Do not expose personal data or credentials. Publish.
5. Click View on GitHub. Copy the real HTTPS repository URL for Moodle. Capture **Figure 4 – repository structure** including README.

## 5. Run GitHub Actions CI/CD
1. GitHub > Actions > Fraud Detection MLOps. Publishing main should trigger a run; otherwise select Run workflow (retrain unchecked).
2. If GitHub asks to enable Actions, enable them for this repo. Wait until ci and staging jobs complete. Inspect failed logs and resolve issues instead of claiming success.
3. Expand staging > Smoke test live REST endpoint. Download the staging-evidence and validated-model artifacts if needed. Capture **Figure 5 – successful workflow** and **Figure 6 – staging smoke test logs**.
4. For optional retraining: choose Run workflow, check retrain. If Kaggle authentication is required, make a Kaggle API token and store it under Settings > Secrets and variables > Actions as KAGGLE_API_TOKEN. Dataset slug is optional repo variable KAGGLE_DATASET_SLUG. Weekly schedule runs on Monday 09:00 UTC. Inspect candidate metrics and quality gate.

## 6. Run Docker Compose
Install Docker Desktop if not installed and ensure the Docker engine is running. Stop Uvicorn with Ctrl+C. In project terminal:
```powershell
docker compose up -d --build --wait
docker compose ps
.\.venv\Scripts\python.exe scripts/smoke.py
```
Open the same http://127.0.0.1:8000/docs. Capture **Figure 7 – Docker Compose containers and HTTP response**. To demonstrate orchestration scaling:
```powershell
docker compose up -d --scale api=2
docker compose restart gateway
docker compose ps
```
Capture **Figure 8 – two API replicas**. Keep Docker running for your instructor demonstration. Shut down later with docker compose down. If instructor specifically requires a public API URL, ask what hosting environment is acceptable: the runner is temporary and localhost only works on your machine; a public endpoint requires approved hosted Docker environment and secure ingress. Do not enter payment details unnecessarily.

## 7. Monitor
Copy your dataset as above or use a fresh authorized labeled batch with the same columns. Run:
```powershell
.\.venv\Scripts\python.exe -m src.monitor --data data/creditcard.csv --out artifacts/monitoring.json
```
Inspect the JSON for PSI, missing values, flags and labeled metrics. Using the original CSV merely demonstrates monitoring; it is not independent evidence of production performance. Capture **Figure 9 – drift monitor output**.

## 8. Submit
- Remote GitHub repository link and/or the repository ZIP if Moodle permits.
- Real API endpoint (local demo at http://127.0.0.1:8000/docs and POST /predict, or approved hosted URL if needed).
- Dockerfile and Compose included in repository.
- README, technical documentation and this user guide.
- Final report PDF, with actual GitHub/Docker screenshots appended if required.
- Check that repository permissions allow your instructor to access it.

The supplied PDF includes verified model and native HTTP results, not screenshots of GitHub or Docker. Those must be captured from your actual run after publishing.
