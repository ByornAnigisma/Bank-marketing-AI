# Bank Marketing Response Prediction – End-to-End AI System

B143 AI Studio – individual project.
Predicts the probability that a bank customer says **yes** to a term-deposit offer during a marketing phone call.

- **Dataset:** UCI Bank Marketing, `bank-additional-full.csv` (41,188 rows) – https://archive.ics.uci.edu/dataset/222/bank+marketing
- **Input:** customer and campaign details (19 fields, no call duration – see *Design decisions*)
- **Output:** response probability and a `contact` / `do_not_contact` decision

---

## 1. Project structure

```
bank-marketing-ai/
├── src/bank_marketing/
│   ├── config.py      # all settings (paths, columns, costs)
│   ├── data.py        # download and load the dataset
│   ├── features.py    # feature engineering + preprocessing
│   ├── train.py       # compare models, pick best, save model + metrics
│   ├── evaluate.py    # metrics, threshold choice, plots
│   ├── analysis.py    # EDA summary, feature importance, cost curve, age-group check
│   ├── predict.py     # loads the saved model, predict_one()
│   ├── api.py         # FastAPI service (/predict, /health, ...)
│   └── monitor.py     # prediction logging + drift (PSI) report
├── dashboard/app.py   # Streamlit dashboard (results, EDA, live prediction, monitoring)
├── tests/             # pytest tests (use fake data, no download needed)
├── models/            # trained model files (created by train.py)
├── reports/           # metrics.json and evaluation plots
├── logs/              # prediction log (created by the API)
├── Dockerfile, render.yaml, .gitlab-ci.yml
├── requirements.txt, requirements-dev.txt
└── README.md
```

## 2. Setup in VS Code

1. Install **Python 3.11+** and **VS Code** with the *Python* and *Jupyter* extensions.
2. Open the `bank-marketing-ai` folder (File → Open Folder).
3. Open a terminal in VS Code (Terminal → New Terminal) and create a virtual environment:

```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

4. Install the packages:

```bash
pip install -r requirements-dev.txt
```

5. Press `Ctrl+Shift+P` → **Python: Select Interpreter** → choose the `.venv` one.

## 3. Run the project (step by step)

```bash
# 1) download the dataset into data/raw/
python -m src.bank_marketing.data

# 2) train, evaluate and save the model + all results (about 1-3 minutes)
python -m src.bank_marketing.train

# 3) open the dashboard (results, charts, live prediction, monitoring)
streamlit run dashboard/app.py

# 4) run the tests
pytest

# 5) start the API (use a second terminal)
uvicorn src.bank_marketing.api:app --reload
```

- Dashboard: http://localhost:8501
- API: http://127.0.0.1:8000 opens the interactive docs page. Click **POST /predict → Try it out → Execute** (an example input is pre-filled).

### Dashboard tabs

| Tab | Shows |
|---|---|
| Overview | final metrics, model comparison vs baseline |
| Data insights | class balance, yes rate by column, interest-rate effect, why `duration` is dropped |
| Model performance | ROC / PR / calibration / confusion plots, cost by threshold, cumulative gains, feature importance |
| Responsible AI | results by age group |
| Try a prediction | form that scores one customer (also logged for monitoring) |
| Monitoring | logged predictions and drift (PSI) per feature |

The dashboard reads the files that `train` creates (`models/` and `reports/`), so it needs no raw data and no notebook.

If the download fails (network or firewall), download the zip manually from the UCI link above, unzip it twice and copy `bank-additional-full.csv` into `data/raw/`.
You can also train on any path: `python -m src.bank_marketing.train --data-path path/to/file.csv`.

### Example API call

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "age": 35, "job": "admin.", "marital": "married", "education": "university.degree",
  "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
  "month": "may", "day_of_week": "mon", "campaign": 2, "pdays": 999, "previous": 0,
  "poutcome": "nonexistent", "emp_var_rate": 1.1, "cons_price_idx": 93.994,
  "cons_conf_idx": -36.4, "euribor3m": 4.857, "nr_employed": 5191.0
}'
```

Response (example values, yours will differ):

```json
{"probability": 0.0466, "decision": "do_not_contact", "threshold": 0.14, "model_version": "20261216-115118"}
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | probability + decision for one customer |
| `GET /health` | liveness check (used by Docker/Render) |
| `GET /model-info` | model name, version, threshold, test metrics |
| `GET /metrics` | request count, errors, contact rate, average latency |

## 4. Docker

```bash
# train first so models/ contains the model, then build and run
docker build -t bank-marketing-api .
docker run -p 8000:8000 bank-marketing-api
```

## 5. Deployment (Render Free)

1. Push the repo to GitLab (include the `models/` and `reports/` folders after training).
2. On Render: **New → Blueprint**, connect the GitLab repo. `render.yaml` creates two free services: the **API** (Docker) and the **dashboard** (Streamlit).
3. Check `https://<api-service>.onrender.com/health` and `/docs`, and open the dashboard service URL.
4. For automatic redeploys, copy the service's *Deploy Hook* URL into GitLab → Settings → CI/CD → Variables as `RENDER_DEPLOY_HOOK_URL`.

Note: the free tier sleeps after inactivity, so the first request can take about a minute.

## 6. CI/CD and model updates (`.gitlab-ci.yml`)

| Stage | What happens |
|---|---|
| `test` | `ruff` lint + `pytest` on every push |
| `train` | downloads data, retrains, stores `models/` and `reports/` as artefacts – runs on a **schedule** (GitLab → Build → Pipeline schedules, e.g. monthly) or manually |
| `build` | builds the Docker image, smoke-tests that the model loads, pushes to the GitLab container registry (default branch only) |
| `deploy` | calls the Render deploy hook |

Each trained model gets a version (`model_version` = training timestamp), a data fingerprint (`data_hash`) and its metrics in `models/model_metadata.json`, so any prediction can be traced to the model that produced it.

## 7. Monitoring

- Every prediction is written to `logs/predictions.jsonl` (inputs, probability, decision, model version).
- `GET /metrics` shows live request count, errors and latency.
- Drift check (compares recent inputs with training data using **PSI**; <0.1 OK, 0.1–0.25 watch, >0.25 alert):

```bash
python -m src.bank_marketing.monitor            # needs at least 200 logged predictions
python -m src.bank_marketing.monitor --min-rows 50
```

- Suggested production actions: retrain when PSI alerts appear on several features, or when the contact rate changes strongly.

## 8. Design decisions (for the report)

| Decision | Reason |
|---|---|
| Drop `duration` | It is only known after the call ends, so it cannot be used to decide *whom to call*. Keeping it would leak the answer (data leakage). |
| Metrics: ROC-AUC, PR-AUC, Brier | Only ~11% say yes, so accuracy is misleading. PR-AUC focuses on the rare class; Brier checks probability quality. |
| Baseline `DummyClassifier` | Gives the minimum score any useful model must beat. |
| Candidates: Logistic Regression, Random Forest, Hist. Gradient Boosting | Simple/explainable → bagging → boosting. Chosen by cross-validated PR-AUC on the training set only. |
| Threshold from out-of-fold predictions and a cost ratio (FN = 5 × FP) | A missed buyer is worse than a wasted call. Threshold is tuned without touching the test set. The ratio is an assumption in `config.py`. |
| `unknown` kept as a category | It can carry signal and avoids dropping rows. |
| `pdays = 999` → flag `previously_contacted` + value 0 | 999 is a code for "never contacted", not a real number of days. |
| One sklearn `Pipeline` (features + model) | The same preprocessing is used in training and in the API, which prevents training/serving mismatch. |
| Pydantic validation in the API | Bad inputs (e.g. age 5) return HTTP 422 instead of a wrong prediction. |
| Fixed `random_state` + data hash | Reproducible results. |

## 9. Mapping to the brief's stages

| Stage in the brief | Where it is |
|---|---|
| 1. Problem framing, requirements | this README (sections 1, 8), report |
| 2. Architecture, data interfaces | `config.py`, `data.py`, `api.py` schema |
| 3. POC, baselines, candidates | `train.py`, dashboard *Overview* / *Data insights* (`cv_comparison` in `reports/metrics.json`) |
| 4. Pipeline, testing, versioning | `features.py`, `train.py`, `tests/`, `model_metadata.json` |
| 5. Inference API, packaging, container | `api.py`, `predict.py`, `Dockerfile` |
| 6. Deployment and reliability | `render.yaml`, `/health`, Docker `HEALTHCHECK` |
| 7. Continuous ML, CI/CD | `.gitlab-ci.yml` (scheduled `train` job) |
| 8. Monitoring, responsible AI | `monitor.py`, `/metrics`, dashboard *Monitoring* and *Responsible AI* tabs |
| 9. Integration, review | this README, report |

## 10. Limitations and future work

- Data is from one Portuguese bank, 2008–2010, during the financial crisis; economic columns may not transfer to today.
- Rows are in time order, but a random split is used, so test results are probably a little optimistic. A time-based split would be more realistic.
- Cost ratio (1 : 5) is an assumption, not real bank data.
- Age and marital status are sensitive; the dashboard shows performance by age group, but a fuller fairness review is future work.
- No ground-truth feedback loop yet: monitoring tracks input drift only, because real outcomes arrive later.
- Future work: probability calibration, hyper-parameter tuning, experiment tracking (MLflow), A/B test of the model vs. random targeting, alerting.
