"""Shared pytest fixtures for the Voyage Analytics test suite."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

MODELS_DIR = PROJECT_ROOT / "models"


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def models_dir() -> Path:
    return MODELS_DIR


@pytest.fixture(scope="session")
def flight_model():
    return joblib.load(MODELS_DIR / "flight_price_model.joblib")


@pytest.fixture(scope="session")
def gender_model():
    return joblib.load(MODELS_DIR / "gender_model.joblib")


@pytest.fixture(scope="session")
def rec_model():
    return joblib.load(MODELS_DIR / "hotel_recommender.joblib")


@pytest.fixture(scope="session")
def metadata() -> dict:
    with open(MODELS_DIR / "model_metadata.json", encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="session")
def examples() -> dict:
    with open(MODELS_DIR / "prediction_examples.json", encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture()
def api_client(tmp_path):
    from api.app import create_app

    app = create_app(model_dir=MODELS_DIR, log_path=tmp_path / "predictions.jsonl", enable_logging=True)
    app.config["TESTING"] = True
    return app.test_client()
