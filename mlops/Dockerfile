# syntax=docker/dockerfile:1.7
# Voyage Analytics serving images (multi-target).
#
# Build the API image (default target):
#   docker build -f mlops/Dockerfile --target api -t voyage-analytics-api:1.0.0 .
# Build the Streamlit image:
#   docker build -f mlops/Dockerfile --target streamlit -t voyage-analytics-app:1.0.0 .
#
# The build context is the repository root; only src/, api/, models/ and the
# requirements files are copied (data, notebooks, reports and MLflow are excluded
# via .dockerignore) so the serving image stays small.

ARG PYTHON_VERSION=3.13

# ----------------------------------------------------------------------------
# API image: Flask app served by Waitress (production WSGI server, POSIX+Windows)
# ----------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS api

# Lets the Jenkins cleanup step prune only this project's dangling images
LABEL voyage-analytics=serving

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VOYAGE_MODEL_DIR=/app/models \
    VOYAGE_PREDICTION_LOG=/app/logs/predictions.jsonl \
    VOYAGE_LOG_PREDICTIONS=1

WORKDIR /app

# Non-root runtime user (matches the Kubernetes securityContext uid/gid 10001)
RUN groupadd --gid 10001 voyage \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin voyage \
    && mkdir -p /app/logs /app/models \
    && chown -R voyage:voyage /app

COPY requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ ./src/
COPY api/ ./api/
COPY models/flight_price_model.joblib models/gender_model.joblib models/hotel_recommender.joblib models/model_metadata.json ./models/

USER 10001:10001
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import json,sys,urllib.request; sys.exit(0 if json.load(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4))['status']=='ok' else 1)"

CMD ["waitress-serve", "--host=0.0.0.0", "--port=8000", "--threads=4", "--ident=voyage-api", "api.app:app"]

# ----------------------------------------------------------------------------
# Streamlit image: interactive control room
# ----------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS streamlit

# Lets the Jenkins cleanup step prune only this project's dangling images
LABEL voyage-analytics=serving

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VOYAGE_MODEL_DIR=/app/models \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

WORKDIR /app

RUN groupadd --gid 10001 voyage \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin voyage \
    && mkdir -p /app/logs /app/models \
    && chown -R voyage:voyage /app

COPY requirements-streamlit.txt ./
RUN pip install --no-cache-dir -r requirements-streamlit.txt

COPY src/ ./src/
COPY streamlit_app/ ./streamlit_app/
COPY models/flight_price_model.joblib models/gender_model.joblib models/hotel_recommender.joblib models/model_metadata.json ./models/
COPY models/flight_price_table.csv models/flight_route_table.csv models/gender_per_class.csv models/gender_confusion.csv models/recommender_metrics.csv models/mlflow_runs.csv models/drift_report.csv ./models/

USER 10001:10001
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).status==200 else 1)"

CMD ["streamlit", "run", "streamlit_app/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
