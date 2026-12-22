# Voyage Analytics: Integrating MLOps in Travel

This project builds three models on a corporate-travel dataset and puts them into production form. The models predict flight prices, classify the recorded gender label and recommend hotels. Around them I built a Flask API, a Streamlit app, tests, MLflow tracking and monitoring, together with files for Docker, Kubernetes, Airflow and Jenkins. The most important finding came from the data: flight price is a fixed table of 490 values, so a normal random split would report a perfect score that means nothing.

## Main results

| Part | Result |
|---|---|
| Flight price, known fare | 490 of 490 prices returned exactly from a table (a lookup, no prediction) |
| Flight price, new cabin or agency on a known route | R² 0.984, RMSE R$ 45.2 |
| Flight price, new route | R² 0.869 ± 0.046, RMSE R$ 123.5 ± 18.6 (5-fold), 90% interval covers 88.0% |
| Gender label (three classes) | Accuracy 56.0% against 33.6% for the majority class, macro F1 0.549 |
| Hotel recommendation | Correct hotel in the top three in 39.9% of cases, against 35.2% for popularity (permutation p = 0.03). The first place is no better (12.6%) |
| API on localhost, one caller | 95% of requests answered within 31 to 41 ms |

![Error of the flight model on known fares, new fares and new routes](reports/figures/fig_31_warm_vs_cold.png)

![Streamlit app, flight price tab](docs/verification/screenshots/streamlit_flight_price.png)

## Data

The data is the *Travel Dataset – Datathon 2019*, a simulated dataset with 1,340 users, 271,888 flight legs and 40,552 hotel bookings. It has no stated licence, so **the CSV files are not in this repository**. Three files go into `data/`: `users.csv`, `flights.csv` and `hotels.csv`.

```
python -m pip install gdown
python scripts/prepare_data.py --download
python scripts/prepare_data.py --verify
```

[data/DATA_SOURCE.md](data/DATA_SOURCE.md) has the links for a manual download, the row counts and the SHA-256 hashes. You do not need the data for the API, the app, the example script or most tests, because the saved models are in `models/`.

## Approach

- **Flight price:** an exact table for known fares and Ridge regression on log price for the rest. I compared it with HistGradientBoosting, Random Forest and Gradient Boosting on unseen fares and on unseen routes.
- **Gender label:** character n-grams of the first name with company and age, in a logistic regression.
- **Hotels:** a weighted score of the user's history, overall popularity and company habits, tested on each user's last booking.
- **Operations:** MLflow holds six runs and two registered models. A pipeline checks the data, trains, and only promotes a model that passes fixed limits. Drift is measured with the population stability index.

## Repository structure

```
api/              Flask API
streamlit_app/    Streamlit app
src/voyage/       data checks, models, monitoring, pipeline tasks
scripts/          training, pipeline runner, examples, data download, static checks
models/           saved models, price table, metrics
mlflow/           tracking database and artifacts
mlops/            Dockerfile, Compose, k8s/, dags/, airflow/, jenkins/
notebooks/        executed notebook
tests/            77 tests
reports/ slides/ docs/   report, slides, API reference, workflow document
```

## How to run

Python 3.13 is required. Run all commands from the repository root.

```
git clone https://github.com/miteshchvm/voyage-analytics-mlops.git
cd voyage-analytics-mlops
python -m venv .venv
.venv\Scripts\activate            # Linux or macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

**One prediction and the tests**

```
python scripts/predict_example.py flight --from "Aracaju (SE)" --to "Brasilia (DF)" --type economic --agency CloudFy
python -m pytest -q tests
```

Without the CSV files, 74 tests pass and 3 are skipped. With them, all 77 pass.

**API** on <http://127.0.0.1:8000>, with the health check at `/health`

```
python -m waitress --host=127.0.0.1 --port=8000 api.app:app
```

**Streamlit app** on <http://localhost:8501>

```
python -m streamlit run streamlit_app/app.py
```

**MLflow, training and the pipeline.** The last two commands need the CSV files. Start the server in its own terminal, or leave it out and training skips the logging.

```
mlflow server --backend-store-uri sqlite:///mlflow/mlflow.db --artifacts-destination mlflow/artifacts --host 127.0.0.1 --port 5000
python scripts/train_all.py
python scripts/run_pipeline.py --skip-train --no-mlflow
```

**Docker, Kubernetes, Airflow and Jenkins.** I have not run these four parts. The files are complete and pass 86 static checks (`python scripts/validate_mlops_artifacts.py`), and `kubectl kustomize mlops/k8s` renders all seven objects. The images were not built, nothing was deployed to a cluster, and the Airflow scheduler and Jenkins were not started. The commands would be:

```
docker compose -f mlops/docker-compose.yml up --build
kubectl apply -k mlops/k8s
docker build -f mlops/airflow/Dockerfile -t voyage-airflow:local mlops/airflow
```

For Jenkins, create a pipeline job that reads `mlops/jenkins/Jenkinsfile`. The [workflow document](docs/MLOPS_WORKFLOW.md) explains each stage.

## Documents

- [Report (PDF)](reports/Voyage_Analytics_MLOps_Report.pdf), also as [Word](reports/Voyage_Analytics_MLOps_Report.docx) and [Markdown](reports/Voyage_Analytics_MLOps_Report.md)
- [Slides (PDF)](slides/Voyage_Analytics_MLOps_Slides.pdf) and [PowerPoint](slides/Voyage_Analytics_MLOps_Slides.pptx)
- [Notebook](notebooks/Voyage_Analytics_MLOps.ipynb)
- [MLOps workflow](docs/MLOPS_WORKFLOW.md) and [API reference](docs/API_REFERENCE.md)

Presentation video: link to be added.

## Limitations

- The data is simulated. It has no demand, season or competitor signal, so the prices say nothing about real airlines. Currency (BRL), km and hours are my assumptions.
- The flight model was chosen on the same five folds that are reported, which makes its score slightly optimistic.
- The gender classifier guesses from first names. It must not be used for decisions about people.
- The hotel choices are almost random, so the recommender is only a starting list.
- The API has no login, rate limit or encryption.

## Author

Mitesh Chavan, MS in Computer Science: Machine Learning & AI Engineering, AlmaBetter. December 2026.
