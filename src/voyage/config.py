"""Central configuration for the Voyage Analytics MLOps project.

All paths are derived from the repository root so the project works from any
working directory. No secrets, credentials or environment-specific paths live
here; deployment settings are read from environment variables in the API.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"
LOGS_DIR = PROJECT_ROOT / "logs"
MLFLOW_DIR = PROJECT_ROOT / "mlflow"

# ---- project metadata (single source of truth for every artefact) ----------
AUTHOR = "Mitesh Chavan"
DATE = "December 2026"
MODULE = "Module 9: Productionization of ML Systems"
PROJECT_TITLE = "Voyage Analytics: Integrating MLOps in Travel"
PROJECT_ID = 95
GITHUB_URL = "https://github.com/miteshchvm/voyage-analytics-mlops"
VIDEO_PLACEHOLDER = "link to be added"

# ---- reproducibility -------------------------------------------------------
RANDOM_STATE = 42
MODEL_VERSION = "1.0.0"
API_VERSION = "v1"

# ---- data files ------------------------------------------------------------
USERS_FILE = "users.csv"
FLIGHTS_FILE = "flights.csv"
HOTELS_FILE = "hotels.csv"

# ---- MLflow -----------------------------------------------------------------
MLFLOW_EXPERIMENT = "voyage-analytics-mlops"
MLFLOW_TRACKING_URI = os.environ.get(
    "VOYAGE_MLFLOW_TRACKING_URI", f"sqlite:///{(MLFLOW_DIR / 'mlflow.db').as_posix()}"
)
MLFLOW_ARTIFACT_ROOT = os.environ.get("VOYAGE_MLFLOW_ARTIFACT_ROOT", str(MLFLOW_DIR / "artifacts"))

# ---- API / serving ----------------------------------------------------------
DEFAULT_API_HOST = "127.0.0.1"
DEFAULT_API_PORT = 8000
DEFAULT_STREAMLIT_PORT = 8501
PREDICTION_LOG_FILE = "predictions.jsonl"

# ---- domain notes -----------------------------------------------------------
# The dataset does not document a currency or the units of ``distance``/``time``.
# Brazilian city names and price magnitudes make BRL the most plausible currency;
# distance/time are consistent with kilometres and hours (~385 km/h). Both are
# assumptions, flagged wherever they appear in user-facing output.
CURRENCY_ASSUMED = "BRL"
CURRENCY_NOTE = (
    "The dataset does not state a currency. Brazilian city names and price "
    "magnitudes suggest Brazilian real (BRL); treat amounts as BRL (assumed)."
)
DISTANCE_UNIT_ASSUMED = "km"
TIME_UNIT_ASSUMED = "hours"
