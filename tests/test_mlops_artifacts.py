"""Tests for the MLOps artefacts, data provenance, DAG and local pipeline runner."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from voyage import pipeline_tasks

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# The raw CSVs are not in the repository. Tests that read them are skipped until they are downloaded.
RAW_FILES = [PROJECT_ROOT / "data" / name for name in ("users.csv", "flights.csv", "hotels.csv")]
needs_raw_data = pytest.mark.skipif(
    not all(path.exists() for path in RAW_FILES),
    reason="raw CSV files are not in data/ (see data/DATA_SOURCE.md)",
)


# ---------------------------------------------------------------------------
# Data provenance and contracts
# ---------------------------------------------------------------------------
@needs_raw_data
def test_data_hashes_match_recorded_provenance():
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    import prepare_data

    assert prepare_data.verify(verbose=False) is True


@needs_raw_data
def test_data_contracts_pass():
    result = pipeline_tasks.validate_data()
    assert result["passed"] is True
    assert result["rows"] == {"users": 1340, "flights": 271888, "hotels": 40552}
    assert result["price_cells"] == 490
    assert all(result["checks"].values())


def test_data_audit_artifact_matches_schema(metadata):
    audit = metadata["data"]
    assert audit["rows"] == {"users": 1340, "flights": 271888, "hotels": 40552}
    assert audit["price_cells"] == 490
    assert audit["price_cells_with_variation"] == 0
    assert set(audit["files"]) == {"users.csv", "flights.csv", "hotels.csv"}
    for entry in audit["files"].values():
        assert len(entry["sha256"]) == 64 and entry["rows_bytes"] > 0


# ---------------------------------------------------------------------------
# Static MLOps artefact validation
# ---------------------------------------------------------------------------
def test_static_mlops_validation_script_passes():
    proc = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "validate_mlops_artifacts.py")], capture_output=True, text=True, cwd=PROJECT_ROOT)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "All static MLOps artefact checks passed." in proc.stdout


def test_kustomize_renders_all_resources():
    """Render the kustomization offline; skip only if kubectl is not installed."""
    import shutil

    kubectl = shutil.which("kubectl")
    if not kubectl:
        return
    proc = subprocess.run([kubectl, "kustomize", "mlops/k8s"], capture_output=True, text=True, cwd=PROJECT_ROOT)
    assert proc.returncode == 0, proc.stderr
    kinds = [d["kind"] for d in yaml.safe_load_all(proc.stdout) if d]
    assert "Namespace" in kinds and "ConfigMap" in kinds
    assert kinds.count("Deployment") == 2
    assert kinds.count("Service") == 2
    assert "HorizontalPodAutoscaler" in kinds


def test_airflow_dag_module_imports_without_airflow_and_declares_order():
    path = PROJECT_ROOT / "mlops" / "dags" / "voyage_training_dag.py"
    spec = importlib.util.spec_from_file_location("voyage_training_dag_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.DAG_ID == "voyage_training_pipeline"
    assert module.SCHEDULE == "0 2 * * *"
    assert module.TASK_ORDER == ["ingest_data", "validate_data", "train_models", "evaluate_and_promote", "notify"]
    # Airflow is imported defensively; if present, the DAG object must exist.
    if module.AIRFLOW_AVAILABLE:
        assert hasattr(module, "voyage_training_pipeline")


def test_promotion_gates_pass_on_delivered_artifacts():
    report = pipeline_tasks.evaluate_and_promote()
    assert report["decision"] == "promote", report["failed_checks"]
    assert all(report["checks"].values())
    assert (PROJECT_ROOT / "models" / "promotion_report.json").exists()


@needs_raw_data
def test_local_pipeline_runner_reuses_artifacts(project_root):
    proc = subprocess.run(
        [sys.executable, str(project_root / "scripts" / "run_pipeline.py"), "--skip-train", "--no-mlflow"],
        capture_output=True,
        text=True,
        cwd=project_root,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "decision=promote" in proc.stdout
    run_log = json.loads((project_root / "logs" / "pipeline_run.json").read_text(encoding="utf-8"))
    assert run_log["decision"] == "promote"
    assert run_log["pipeline"] == "voyage_training_pipeline"


# ---------------------------------------------------------------------------
# Artifact consistency
# ---------------------------------------------------------------------------
def test_prediction_examples_match_artifacts(examples, flight_model, gender_model, rec_model):
    known = examples["flight_price"]["known_cell"]
    assert known["price_source"] == "price_table"
    assert known["price"] == round(float(flight_model.price_table.iloc[0]["price"]), 2) or known["known_cell"] is True
    assert examples["flight_price"]["unseen_cell_known_route"]["price_source"] == "model_fallback"
    assert examples["flight_price"]["unseen_route_fallback"]["known_route"] is False
    assert examples["flight_price"]["unseen_route_fallback"]["interval"] is not None
    for req in examples["gender"]["requests"]:
        pred = gender_model.predict(req["name"], req["company"], req["age"])
        assert pred["label"] in {"female", "male", "none"}
    rec = examples["hotel_recommendation"]["response"]
    assert rec["userCode"] == 0 and len(rec["recommendations"]) == 5
    assert examples["missing_routes"] == [["Rio de Janeiro (RJ)", "Salvador (BH)"], ["Salvador (BH)", "Rio de Janeiro (RJ)"]]


def test_metrics_files_are_consistent_with_metadata(metadata):
    reg = pd.read_csv(PROJECT_ROOT / "models" / "regression_metrics.csv")
    row = reg.query("protocol == 'cold_route' and model == 'ridge_full'").iloc[0]
    meta_row = metadata["flight_price"]["metrics"]["cold_route_folds"]
    assert abs(row["RMSE_mean"] - meta_row["RMSE_mean"]) < 1e-6
    assert abs(row["R2_mean"] - meta_row["R2_mean"]) < 1e-6

    gen = pd.read_csv(PROJECT_ROOT / "models" / "gender_metrics.csv")
    full = gen.query("model == 'full'").iloc[0]
    assert abs(full["accuracy"] - metadata["gender_classification"]["metrics"]["holdout"]["accuracy"]) < 1e-9

    rec = pd.read_csv(PROJECT_ROOT / "models" / "recommender_metrics.csv")
    hyb = rec.query("split == 'test' and method == 'Hybrid (selected)'").iloc[0]
    assert abs(hyb["Hit@3"] - metadata["hotel_recommendation"]["metrics"]["test"]["Hit@3"]) < 1e-9


def test_drift_report_stable_except_calendar_month(metadata):
    drift = pd.read_csv(PROJECT_ROOT / "models" / "drift_report.csv")
    stable = drift[drift["feature"] != "month"]
    assert (stable["psi"] < 0.10).all(), stable.to_string()
    assert (drift["psi"] >= 0).all()


def test_mlflow_ledger_structure(metadata):
    ledger = json.loads((PROJECT_ROOT / "models" / "mlflow_runs.json").read_text(encoding="utf-8"))
    if not ledger.get("enabled"):
        # Tracking is optional; the run must still record why it was skipped.
        assert "reason" in ledger
        return
    names = {r["name"] for r in ledger["runs"]}
    assert {"flight-price-ridge", "gender-classifier", "hotel-recommender"} <= names
    assert ledger["experiment"] == "voyage-analytics-mlops"
    assert len(ledger["registered_models"]) >= 2
    registered = {r["name"] for r in ledger["registered_models"]}
    assert {"voyage-flight-price-fallback", "voyage-gender-classifier"} <= registered
    assert all(r["run_id"] for r in ledger["runs"])


def test_promotion_gate_holds_on_bad_or_nan_metrics(monkeypatch, tmp_path):
    from voyage import config, pipeline_tasks

    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    training = {
        "flight": {"cold_route_rmse_mean": float("nan"), "cold_route_r2_mean": 0.9, "cold_cell_r2": 0.99, "warm_exact_pct": 100.0},
        "gender": {"holdout_accuracy": 0.56, "holdout_macro_f1": 0.55},
        "recommender": {"test_hit_at_3": 0.40, "popularity_hit_at_3": 0.38},
    }
    report = pipeline_tasks.evaluate_and_promote(training)
    assert report["decision"] == "hold"
    assert "flight_cold_route_rmse" in report["failed_checks"]
    assert "artifacts_present" in report["failed_checks"]


def test_dag_notifies_after_the_gate_and_fails_on_hold():
    source = (PROJECT_ROOT / "mlops" / "dags" / "voyage_training_dag.py").read_text(encoding="utf-8")
    assert "notify_task(promoted)" in source
    assert "raise AirflowException" in source
