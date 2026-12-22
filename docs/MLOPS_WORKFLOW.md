# MLOps workflow, stage by stage

**Project:** Voyage Analytics: Integrating MLOps in Travel | **Author:** Mitesh Chavan | **Date:** December 2026 | **Model version:** 1.0.0

This document explains each stage of the MLOps workflow. It covers every tool in the brief: the REST API, Streamlit, Docker, Kubernetes, Airflow, CI/CD and MLflow. MLflow comes first because it records how the model was made. The examples follow the flight price model.

## Status of each stage

| Stage | Main file | Status | Screenshot |
|---|---|---|---|
| 1. MLflow tracking | `src/voyage/tracking.py`, `scripts/train_all.py` | RUN | Real, three images |
| 2. REST API | `api/app.py` | RUN | Real, one image |
| 3. Streamlit app | `streamlit_app/app.py` | RUN | Real, five images |
| 4. Docker | `mlops/Dockerfile`, `mlops/docker-compose.yml` | NOT RUN | None |
| 5. Kubernetes | `mlops/k8s/` | NOT RUN | None |
| 6. Airflow | `mlops/dags/voyage_training_dag.py` | Task functions RUN, scheduler NOT RUN | None |
| 7. Jenkins CI/CD | `mlops/jenkins/Jenkinsfile` | NOT RUN | None |

RUN means that it was started, used, and recorded. NOT RUN means that the files are complete and were checked by static validation (86 checks) but were never started. Each of these sections ends with the commands to run the stage.

## The workflow in one view

![Architecture: solid boxes were run, dashed boxes were not](../reports/figures/fig_29_architecture.png)

| From | To | What moves between them |
|---|---|---|
| CSV files | Data checks | Three tables, checked against 11 rules |
| Data checks | Training | 490 flight prices, users, hotel bookings |
| Training | `models/` | Three saved models, price table, metrics |
| Training | MLflow | Settings, scores, files, data hash |
| `models/` | API and Streamlit app | The same files, loaded once |
| API and app | Docker image, then Kubernetes | Code and models in one image tag |
| API | Monitoring | One log line for each successful prediction |

---

## 1. MLflow tracking

**Status: RUN**

**Purpose.** To answer two questions later: which model is this, and how was it made?

**How it works.**

1. The training script asks if the tracking server answers. If it does not, training continues and skips the logging.
2. It opens the experiment `voyage-analytics-mlops`.
3. It logs six runs: Ridge, three tree models for comparison, the gender classifier and the recommender.
4. It registers two models in the model registry.
5. It writes a copy of the run list to `models/mlflow_runs.json`.

| Run | Settings | Scores | Files |
|---|---|---|---|
| `flight-price-ridge` | 9, such as alpha, features and interval limits | 10, for both cold tests and the stored fares | Model, price table, route table, metric tables |
| `flight-price-hgb_full`, `rf_full`, `gbr_full` | 4 each | 5 each | None, comparison only |
| `gender-classifier` | 6 | 9 | Model and metric tables |
| `hotel-recommender` | 6 | 8 | Model and metric tables |

The price runs also carry the SHA-256 hash of the flights file. It connects a model to the exact data it was trained on.

**Limits.** No version is marked as the live one. The API loads its files from `models/` and does not read the registry.

![MLflow: the six runs with their scores](verification/screenshots/mlflow_ui.png)

![MLflow: the Ridge run with its settings and scores](verification/screenshots/mlflow_run_ridge.png)

![MLflow: the model registry with the price model, version 1](verification/screenshots/mlflow_registry.png)

---

## 2. REST API

**Status: RUN**

**Purpose.** To let any program ask for a price over HTTP and get a JSON answer.

**What happens in one price request.**

| Step | What the code does | Where |
|---|---|---|
| 1 | Gives the request an ID and reads the JSON body | `predict_flight_price` in `api/app.py` |
| 2 | Refuses unknown fields with status 400 | `_check_fields` |
| 3 | Checks cities, cabin and agency. Wrong values get status 422 and a code | `_resolve` in `src/voyage/regression.py` |
| 4 | Returns the stored price if the fare is one of the 490 known fares | `predict_one` |
| 5 | Otherwise predicts with Ridge and adds a range | `predict_one` |
| 6 | Writes one log line and sends the reply | `_price_one` |

**Endpoints.**

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Loads all three models, or returns 503 if one is missing or cannot be loaded |
| `/api/v1/metadata` | GET | Versions, features, scores and limits |
| `/api/v1/predict/flight-price` | POST | One price |
| `/api/v1/predict/flight-price/batch` | POST | 1 to 1,000 prices |
| `/api/v1/predict/gender` | POST | Recorded gender label with a warning |
| `/api/v1/recommend/hotels` | POST | Ranked hotels |
| `/api/v1/monitoring/summary` | GET | Prediction log and drift |

**Example: a route that is not in the data.**

```json
{"from": "Rio de Janeiro (RJ)", "to": "Salvador (BH)", "flightType": "economic",
 "agency": "CloudFy", "distance": 620, "time": 1.61}
```

```json
{"prediction": {"price": 763.30, "price_source": "model_fallback", "known_route": false,
   "interval": {"low": 590.69, "high": 969.89, "level": 0.9}, "currency": "BRL",
   "currency_assumed": true, "model_version": "1.0.0"},
 "meta": {"request_id": "...", "latency_ms": 6.1}}
```

The reply is shortened. The range is a nominal 90 percent interval. On held-out routes it covered 88 percent of the prices.

**Response time.** 40 calls to each endpoint, one caller, on one computer. This is not a load test.

| Request | Half within | 95 percent within |
|---|---:|---:|
| Stored fare | 15.3 ms | 30.5 ms |
| New fare on a known route | 19.9 ms | 34.7 ms |
| New route | 25.6 ms | 36.4 ms |
| Batch of 3 | 31.0 ms | 40.7 ms |

**Limits.** No login, no rate limit and no encryption. The full contract is in `docs/API_REFERENCE.md`.

![REST API: real requests, replies and errors from the running server](verification/screenshots/api_live.png)

---

## 3. Streamlit app

**Status: RUN**

**Purpose.** To let a person use the models without writing code, and to show where each answer comes from.

**How it works.** The app loads the same model files and the same Python code as the API, so both give the same price. It has five tabs: flight price, gender classifier, hotel recommender, monitoring, and limits.

**Known fare.** The label says that the price comes from the table.

![Streamlit: a stored fare with the other fares on the route](verification/screenshots/streamlit_flight_price.png)

**New route.** The label changes and the range appears.

![Streamlit: a new route with the predicted price and its range](verification/screenshots/streamlit_unseen_route.png)

**Monitoring tab.** Main scores, MLflow runs, drift and the prediction log.

![Streamlit: the monitoring tab](verification/screenshots/streamlit_monitoring.png)

**The other two models.**

![Streamlit: gender classifier with probabilities and the warning](verification/screenshots/streamlit_gender.png)

![Streamlit: hotel recommender with reasons](verification/screenshots/streamlit_recommender.png)

---

## 4. Docker deployment

**Status: NOT RUN**

**Purpose.** To pack the code, the library versions and the model into one unit that runs the same way on every machine.

**The API image, line by line.**

| Part of `mlops/Dockerfile` | What it does | Why |
|---|---|---|
| `FROM python:3.13-slim AS api` | Starts from a small Python image | Less to download and less to attack |
| `useradd --uid 10001` | Creates an ordinary user | The app does not run as administrator |
| `COPY requirements-api.txt`, then `pip install` | Installs fixed versions before the code | A code change does not reinstall the libraries |
| `COPY src/`, `api/`, `models/...` | Adds only what serving needs | No notebooks, tests or flight data |
| `HEALTHCHECK` | Calls `/health` every 30 seconds | Docker can see a broken app |
| `CMD waitress-serve` | Starts the server on port 8000 with four threads | Waitress is made for real traffic |

A second target in the same file builds the Streamlit image on port 8501. `mlops/docker-compose.yml` starts both. The app waits until the API is healthy.

**One fault found by the review.** The saved models need the library `pyarrow`. The API image did not install it. In a test with exactly the packages of the image, `/health` returned 200 and every price request failed. The library is now in the list, and `/health` loads the models.

**How to run it.** There is no screenshot of this stage, because the images were not built. These commands build both images and start both containers:

```
docker build -f mlops/Dockerfile --target api -t voyage-analytics-api:1.0.0 .
docker build -f mlops/Dockerfile --target streamlit -t voyage-analytics-app:1.0.0 .
docker compose -f mlops/docker-compose.yml up -d
docker compose -f mlops/docker-compose.yml ps
```

---

## 5. Kubernetes deployment

**Status: NOT RUN**

**Purpose.** To keep the API running when a copy fails, to update it without a gap, and to add copies when it is busy.

| File | Object | Main settings |
|---|---|---|
| `namespace.yaml` | Namespace `voyage-analytics` | Strict pod security |
| `configmap.yaml` | Settings | Model folder, log path |
| `deployment.yaml` | API deployment | 2 pods, with one extra and none missing during an update |
| `service.yaml` | API service | Port 80 to port 8000 |
| `hpa.yaml` | Autoscaler | 2 to 6 pods, target 70 percent CPU |
| `streamlit.yaml` | App deployment and service | 1 pod, port 8501 |
| `kustomization.yaml` | List of files and image tags | One command deploys all |

**Health probes.** All three call `/health`. The startup probe allows up to 60 seconds to load the models. The readiness probe decides if a pod gets traffic. The liveness probe restarts a pod that stops answering.

**Resources.** Each API pod asks for 0.1 CPU and 256 MB, and may use up to 0.5 CPU and 512 MB. The running API used about 178 MB with all models loaded.

**Scaling.** The rule uses CPU only. The memory of this process stays about the same with or without traffic, so it says nothing about load. The autoscaler waits one minute before adding pods and five minutes before removing them.

**What was checked.** `kubectl kustomize` renders all 7 objects without errors. The output is in `docs/verification/kubectl_kustomize.yaml`. Nothing was applied to a cluster.

**How to run it.** There is no screenshot of this stage, because no cluster was used. With the two images built and a local cluster running (for example Docker Desktop), these commands deploy the project and show the pods:

```
kubectl apply -k mlops/k8s
kubectl -n voyage-analytics rollout status deployment/voyage-analytics-api
kubectl -n voyage-analytics get pods,svc,hpa
kubectl -n voyage-analytics port-forward svc/voyage-analytics-api 8080:80
```

The autoscaler also needs the Kubernetes metrics server.

---

## 6. Scheduling with Airflow

**Status: task functions RUN, scheduler NOT RUN**

**Purpose.** To retrain every day at 02:00 UTC, and to stop a weak model.

| Task | What it does | If it fails |
|---|---|---|
| `ingest_data` | Records size and hash of the three files | Tries again once |
| `validate_data` | Checks 11 data rules | Stops the run, because a second try cannot fix bad data |
| `train_models` | Evaluates, trains and saves all models | Tries again once, at most 45 minutes |
| `evaluate_and_promote` | Compares scores with fixed limits | Decision `hold` |
| `notify` | Always runs and reports the result | Marks the run as failed unless the decision is `promote` |

**The gate, with the values from the last run.**

| Check | Limit | Measured |
|---|---:|---:|
| Error on new routes (RMSE) | at most 150 | 123.5 |
| R² on new routes | at least 0.80 | 0.869 |
| R² on new fares, known route | at least 0.95 | 0.985 |
| Stored fares exact | 100% | 100% |
| Gender accuracy and macro F1 | at least 0.50 | 0.560 and 0.549 |
| Hotel in top three, compared with popularity | not lower than 0.352 | 0.399 |
| All model files present | yes | yes |

The decision was `promote`. It is stored in `models/promotion_report.json`.

**What was run.** `scripts/run_pipeline.py` runs the same five functions without Airflow. The DAG file was also loaded with the Airflow 3.4.1 packages: five tasks in one chain, the right schedule, no import errors. Airflow does not support Windows directly, so the scheduler runs in a container.

**Limits.** The gate does not compare with the current model. Training writes to `models/` before the gate, so after a `hold` the previous files must be restored. The row-count rules fit this dataset only and must become ranges for new data.

**How to run it.** The first command runs the task functions without Airflow. It needs the three CSV files. The others start Airflow in a container. There is no screenshot of the scheduler, because it was not started.

```
python scripts/run_pipeline.py --skip-train --no-mlflow
docker build -f mlops/airflow/Dockerfile -t voyage-airflow:local mlops/airflow
docker run -d --name voyage-airflow -p 127.0.0.1:8090:8080 -v "${PWD}:/opt/voyage" voyage-airflow:local standalone
docker exec voyage-airflow airflow dags unpause voyage_training_pipeline
docker exec voyage-airflow airflow dags trigger voyage_training_pipeline
```

---

## 7. CI/CD pipeline with Jenkins

**Status: NOT RUN**

**Purpose.** To test, build and deploy every code change in the same way.

| Stage | What it does | When |
|---|---|---|
| 1. Checkout | Gets the code | Always |
| 2. Install dependencies | New environment with fixed versions | Always |
| 3. Static validation | Compiles the code and runs 86 checks on the deployment files | Always |
| 4. Validate data contracts | The 11 data rules | Always |
| 5. Train, track and evaluate | Trains and applies the gate | Always |
| 6. Tests | 77 tests with a test report | Always |
| 7. Build images | API and app image, tagged with the build number | Always |
| 8. Push images | Sends them to a registry | Main branch and `PUSH_IMAGE` on |
| 9. Deploy to Kubernetes | Sets the new tag, applies, waits for the rollout | Main branch and `DEPLOY` on |
| 10. Smoke test | Health check and one price request | Main branch and `DEPLOY` on |
| 11. Archive artefacts | Keeps reports, models and evidence | Always |

**Safety.** Push and deploy are off by default. Passwords and cluster access come from the Jenkins credential store and are not in the repository.

**What was checked.** The file structure, all 11 stages, the conditions and the use of credentials. The Python stages use commands that also run locally. The build, push, deploy and smoke-test stages have not run anywhere.

**How to run it.** There is no screenshot of this stage, because no Jenkins server was started. In Jenkins, create a Pipeline job of the type "Pipeline script from SCM", enter the repository URL and the branch `*/main`, and set the script path to `mlops/jenkins/Jenkinsfile`. The three CSV files must be placed in `data/` before stage 4, because they are not in the repository. `mlops/jenkins/Dockerfile` defines a Jenkins image with the needed plugins for a local test.

---

## 8. Monitoring

**Status: RUN on local requests and on two periods of the same dataset**

| What | How it is measured today | What is missing |
|---|---|---|
| Service | One log line per successful prediction: price, source, time | One shared log, because in Kubernetes each pod has its own |
| Data | Population stability index for nine columns | A comparison with live requests |
| Model | The new-route test at every retraining | True prices after booking |

Almost every column has an index below 0.01. Only the calendar month moves, with 0.24. The price model does not use the month.

![Drift index for nine columns](../reports/figures/fig_28_drift.png)

**Proposed alerts, not connected:** drift above 0.25, 95 percent of requests slower than 500 ms, more than 2 percent server errors, or a new model more than 10 percent worse than the current one.

---

## 9. Where the evidence is

| Evidence | Location |
|---|---|
| Screenshots | `docs/verification/screenshots/` |
| API requests, replies and times | `docs/verification/api_live_evidence.html`, `docs/verification/api_benchmark.json` |
| Rendered Kubernetes objects | `docs/verification/kubectl_kustomize.yaml` |
| Decision of the gate | `models/promotion_report.json` |
| MLflow run list | `models/mlflow_runs.json` |
| Static checks of the deployment files | `scripts/validate_mlops_artifacts.py` |
