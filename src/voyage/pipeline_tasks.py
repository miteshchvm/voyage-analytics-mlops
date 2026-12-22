"""Task functions shared by the Airflow DAG and the local pipeline runner.

Each task returns a small JSON-serialisable dict (Airflow XCom-friendly) and
performs one stage of the workflow:

    ingest_data → validate_data → train_models → evaluate_and_promote → notify

The heavy lifting lives in the model modules and in ``scripts/train_all.py``;
these wrappers add orchestration concerns: data contracts, audit files, promotion
gates and run summaries. They can be executed by Airflow (``mlops/dags``) or
locally with ``scripts/run_pipeline.py``: the latter is how this capstone
verifies the workflow without a live Airflow deployment.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from . import config, data

PROJECT_ROOT = config.PROJECT_ROOT
PROMOTION_THRESHOLDS = {
    "flight_cold_route_rmse_max": 150.0,
    "flight_cold_route_r2_min": 0.80,
    "flight_cold_cell_r2_min": 0.95,
    "flight_warm_exact_pct_min": 100.0,
    "gender_holdout_accuracy_min": 0.50,
    "gender_holdout_macro_f1_min": 0.50,
    "recommender_hit3_min_popularity_delta": 0.0,
}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)


# ---------------------------------------------------------------------------
# 1. Ingest
# ---------------------------------------------------------------------------
def ingest_data(data_dir: str | Path | None = None) -> dict:
    """Confirm the three source files exist and record sizes and SHA-256 hashes."""
    data_dir = Path(data_dir or config.DATA_DIR)
    files = {}
    for name in (config.USERS_FILE, config.FLIGHTS_FILE, config.HOTELS_FILE):
        path = data_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Required data file missing: {path}")
        files[name] = {"path": str(path), "bytes": path.stat().st_size, "sha256": data.sha256_file(path)}
    return {"stage": "ingest", "data_dir": str(data_dir), "files": files, "ingested_at": _now()}


# ---------------------------------------------------------------------------
# 2. Validate
# ---------------------------------------------------------------------------
def validate_data(ingest: dict | None = None, data_dir: str | Path | None = None) -> dict:
    """Run the data-quality audit and enforce hard data contracts."""
    data_dir = Path(data_dir or (ingest or {}).get("data_dir") or config.DATA_DIR)
    users, flights, hotels = data.load_all(data_dir)
    audit = data.data_audit(users, flights, hotels, data_dir=data_dir)
    checks = {
        "users_rows_expected": audit["users"]["rows"] == 1340,
        "flights_rows_expected": audit["flights"]["rows"] == 271888,
        "hotels_rows_expected": audit["hotels"]["rows"] == 40552,
        "no_missing_values": (audit["users"]["missing"] + audit["flights"]["missing"] + audit["hotels"]["missing"]) == 0,
        "no_duplicate_rows": (audit["users"]["duplicate_rows"] + audit["flights"]["duplicate_rows"] + audit["hotels"]["duplicate_rows"]) == 0,
        "travel_code_linkage_complete": audit["linkage"]["hotel_travelcodes_in_flights_pct"] == 100.0,
        "user_linkage_complete": audit["linkage"]["hotel_users_in_users_pct"] == 100.0 and audit["linkage"]["flight_users_in_users_pct"] == 100.0,
        "price_constant_within_cells": audit["flights"]["cells_with_price_variation"] == 0,
        "price_cells_expected": audit["flights"]["price_table_cells"] == 490,
        "hotel_total_equals_days_x_price": audit["hotels"]["max_total_minus_days_x_price"] < 1e-6,
        "one_hotel_per_place": audit["hotels"]["hotels_per_place_max"] == 1,
    }
    failed = [k for k, v in checks.items() if not v]
    audit["contract_checks"] = checks
    audit["contract_passed"] = not failed
    audit["validated_at"] = _now()
    _write_json(config.MODELS_DIR / "data_audit.json", audit)
    if failed:
        raise ValueError(f"Data contract failed: {', '.join(failed)}")
    return {
        "stage": "validate",
        "passed": True,
        "checks": checks,
        "rows": {"users": audit["users"]["rows"], "flights": audit["flights"]["rows"], "hotels": audit["hotels"]["rows"]},
        "price_cells": audit["flights"]["price_table_cells"],
        "audit_path": str(config.MODELS_DIR / "data_audit.json"),
        "validated_at": audit["validated_at"],
    }


# ---------------------------------------------------------------------------
# 3. Train (reuses the single reproducible training entry point)
# ---------------------------------------------------------------------------
def train_models(run_mlflow: bool = True, permutation_iters: int = 100, data_dir: str | Path | None = None) -> dict:
    """Run the full training/evaluation/packaging pipeline and summarise it."""
    scripts_dir = str(PROJECT_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_all as train_module  # type: ignore  # scripts/train_all.py

    if data_dir is not None:
        os.environ["VOYAGE_DATA_DIR"] = str(data_dir)
    metadata = train_module.train_all(run_mlflow=run_mlflow, permutation_iters=permutation_iters)
    fm = metadata["flight_price"]["metrics"]
    gm = metadata["gender_classification"]["metrics"]
    rec = metadata["hotel_recommendation"]["metrics"]
    return {
        "stage": "train",
        "trained_at": metadata["trained_at"],
        "duration_seconds": metadata["duration_seconds"],
        "flight": {
            "cold_route_rmse_mean": fm["cold_route_folds"]["RMSE_mean"],
            "cold_route_r2_mean": fm["cold_route_folds"]["R2_mean"],
            "cold_cell_r2": fm["cold_cell"]["R2"],
            "warm_exact_pct": metadata["flight_price"]["warm_table_check"]["exact_match_pct"],
        },
        "gender": {
            "holdout_accuracy": gm["holdout"]["accuracy"],
            "holdout_macro_f1": gm["holdout"]["macro_f1"],
            "cv_accuracy_mean": gm["cv"]["accuracy_mean"],
        },
        "recommender": {
            "test_hit_at_3": rec["test"]["Hit@3"],
            "popularity_hit_at_3": rec["popularity_test"]["Hit@3"],
            "test_ndcg_at_3": rec["test"]["NDCG@3"],
        },
        "mlflow_enabled": bool(metadata.get("mlflow", {}).get("enabled")),
        "metadata_path": str(config.MODELS_DIR / "model_metadata.json"),
    }


# ---------------------------------------------------------------------------
# 4. Evaluate and promote (quality gate)
# ---------------------------------------------------------------------------
# The gate compares metrics with fixed thresholds. A NaN metric fails every comparison,
# so it holds the release. It does not compare with the previous champion model, and the
# training step has already written its files to models/ before the gate runs.
def evaluate_and_promote(training: dict | None = None) -> dict:
    """Apply promotion gates against recorded metrics and write a promotion report."""
    meta_path = config.MODELS_DIR / "model_metadata.json"
    if training is None:
        if not meta_path.exists():
            raise FileNotFoundError("No model metadata found; run the train stage first.")
        with open(meta_path, encoding="utf-8") as fh:
            metadata = json.load(fh)
        training = {
            "flight": {
                "cold_route_rmse_mean": metadata["flight_price"]["metrics"]["cold_route_folds"]["RMSE_mean"],
                "cold_route_r2_mean": metadata["flight_price"]["metrics"]["cold_route_folds"]["R2_mean"],
                "cold_cell_r2": metadata["flight_price"]["metrics"]["cold_cell"]["R2"],
                "warm_exact_pct": metadata["flight_price"]["warm_table_check"]["exact_match_pct"],
            },
            "gender": {
                "holdout_accuracy": metadata["gender_classification"]["metrics"]["holdout"]["accuracy"],
                "holdout_macro_f1": metadata["gender_classification"]["metrics"]["holdout"]["macro_f1"],
            },
            "recommender": {
                "test_hit_at_3": metadata["hotel_recommendation"]["metrics"]["test"]["Hit@3"],
                "popularity_hit_at_3": metadata["hotel_recommendation"]["metrics"]["popularity_test"]["Hit@3"],
            },
        }
    th = PROMOTION_THRESHOLDS
    f, g, r = training["flight"], training["gender"], training["recommender"]
    artifacts = [
        "flight_price_model.joblib",
        "flight_price_table.csv",
        "flight_route_table.csv",
        "gender_model.joblib",
        "hotel_recommender.joblib",
        "model_metadata.json",
        "prediction_examples.json",
    ]
    artifact_checks = {name: (config.MODELS_DIR / name).exists() for name in artifacts}
    checks = {
        "artifacts_present": all(artifact_checks.values()),
        "flight_cold_route_rmse": f["cold_route_rmse_mean"] <= th["flight_cold_route_rmse_max"],
        "flight_cold_route_r2": f["cold_route_r2_mean"] >= th["flight_cold_route_r2_min"],
        "flight_cold_cell_r2": f["cold_cell_r2"] >= th["flight_cold_cell_r2_min"],
        "flight_warm_cells_exact": f["warm_exact_pct"] >= th["flight_warm_exact_pct_min"],
        "gender_holdout_accuracy": g["holdout_accuracy"] >= th["gender_holdout_accuracy_min"],
        "gender_macro_f1": g["holdout_macro_f1"] >= th["gender_holdout_macro_f1_min"],
        "recommender_beats_popularity_hit3": (r["test_hit_at_3"] - r["popularity_hit_at_3"]) >= th["recommender_hit3_min_popularity_delta"],
    }
    failed = [k for k, v in checks.items() if not v]
    decision = "promote" if not failed else "hold"
    report = {
        "stage": "evaluate_and_promote",
        "decision": decision,
        "failed_checks": failed,
        "checks": checks,
        "artifact_checks": artifact_checks,
        "observed": {
            "flight_cold_route_rmse_mean": round(float(f["cold_route_rmse_mean"]), 3),
            "flight_cold_route_r2_mean": round(float(f["cold_route_r2_mean"]), 4),
            "flight_cold_cell_r2": round(float(f["cold_cell_r2"]), 4),
            "flight_warm_exact_pct": float(f["warm_exact_pct"]),
            "gender_holdout_accuracy": round(float(g["holdout_accuracy"]), 4),
            "gender_holdout_macro_f1": round(float(g["holdout_macro_f1"]), 4),
            "recommender_test_hit3": round(float(r["test_hit_at_3"]), 4),
            "recommender_popularity_hit3": round(float(r["popularity_hit_at_3"]), 4),
        },
        "thresholds": th,
        "evaluated_at": _now(),
    }
    _write_json(config.MODELS_DIR / "promotion_report.json", report)
    return report


# ---------------------------------------------------------------------------
# 5. Notify
# ---------------------------------------------------------------------------
def notify(decision: dict) -> dict:
    """Record the pipeline outcome and optionally POST it to a webhook."""
    payload = {
        "stage": "notify",
        "pipeline": "voyage_training_pipeline",
        "decision": decision.get("decision"),
        "failed_checks": decision.get("failed_checks", []),
        "observed": decision.get("observed", {}),
        "notified_at": _now(),
    }
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(config.LOGS_DIR / "pipeline_run.json", payload)
    webhook = os.environ.get("VOYAGE_NOTIFY_WEBHOOK", "").strip()
    if webhook:
        try:
            body = json.dumps({"text": f"Voyage training pipeline: {payload['decision']} ({len(payload['failed_checks'])} failed checks)"}).encode()
            req = urllib.request.Request(webhook, data=body, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=8) as resp:  # nosec - user-configured webhook
                payload["webhook_status"] = int(resp.status)
        except Exception as exc:  # pragma: no cover - external dependency
            payload["webhook_error"] = f"{type(exc).__name__}: {exc}"
    else:
        payload["webhook"] = "not configured (set VOYAGE_NOTIFY_WEBHOOK to enable)"
    _write_json(config.LOGS_DIR / "pipeline_run.json", payload)
    return payload
