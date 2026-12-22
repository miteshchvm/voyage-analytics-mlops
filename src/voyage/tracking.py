"""MLflow experiment tracking and model-registry helpers.

The project logs to a local MLflow tracking server backed by SQLite:

    mlflow server --backend-store-uri sqlite:///mlflow/mlflow.db \
                  --artifacts-destination mlflow/artifacts --port 5000

``scripts/train_all.py`` connects to ``VOYAGE_MLFLOW_TRACKING_URI`` (default
``http://127.0.0.1:5000``) and skips tracking gracefully when the server is not
reachable, so training and tests never depend on a running MLflow server.
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config

DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"


def tracking_uri() -> str:
    """Resolve the MLflow tracking URI from the environment or the local default."""
    return os.environ.get("VOYAGE_MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI).rstrip("/")


def server_reachable(uri: str | None = None, timeout: float = 2.5) -> bool:
    """Return True when the MLflow tracking server answers its health check."""
    uri = (uri or tracking_uri()).rstrip("/")
    if not uri.startswith("http"):
        return False
    try:
        import requests

        return requests.get(f"{uri}/health", timeout=timeout).status_code == 200
    except Exception:
        return False


def setup_mlflow(experiment_name: str = config.MLFLOW_EXPERIMENT, uri: str | None = None) -> tuple[str, str]:
    """Connect to MLflow and ensure the experiment exists. Returns ``(exp_id, uri)``."""
    import mlflow
    from mlflow.tracking import MlflowClient

    uri = (uri or tracking_uri()).rstrip("/")
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        exp_id = client.create_experiment(experiment_name)
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_name=experiment_name)
    return exp_id, uri


def _clean(value):
    """Make a parameter/metric value safe for MLflow (no NaN/inf, short strings)."""
    if isinstance(value, (bool,)):
        return str(value)
    if isinstance(value, (int,)):
        return int(value)
    if isinstance(value, float):
        return None if not math.isfinite(value) else float(value)
    if isinstance(value, (list, tuple)):
        return ", ".join(map(str, value))[:250]
    if isinstance(value, dict):
        return json.dumps(value, default=str)[:250]
    return str(value)[:250]


def log_run(
    name: str,
    params: dict | None = None,
    metrics: dict | None = None,
    artifacts: list[Path | str] | None = None,
    tags: dict | None = None,
    sklearn_model=None,
    register_as: str | None = None,
    model_artifact_name: str = "model",
) -> dict:
    """Log one MLflow run (params, metrics, artifacts, optional registered sklearn model)."""
    import mlflow
    from mlflow.tracking import MlflowClient

    base_tags = {"project": config.PROJECT_TITLE, "author": config.AUTHOR, "model_version": config.MODEL_VERSION}
    base_tags.update(tags or {})
    model_info = None
    with mlflow.start_run(run_name=name, tags={k: str(v) for k, v in base_tags.items()}) as run:
        for k, v in (params or {}).items():
            mlflow.log_param(k, _clean(v))
        for k, v in (metrics or {}).items():
            cv = _clean(v)
            if cv is not None:
                mlflow.log_metric(k, cv)
        for artifact in artifacts or []:
            p = Path(artifact)
            if p.exists():
                mlflow.log_artifact(str(p), artifact_path="artifacts")
            else:
                mlflow.set_tag("missing_artifact", f"{p.name};{str(mlflow.get_tracking_uri())}")
        if sklearn_model is not None:
            try:
                mlflow.sklearn.log_model(
                    sklearn_model,
                    name=model_artifact_name,
                    registered_model_name=register_as,
                    input_example=None,
                )
                model_info = {"logged": True, "artifact": model_artifact_name, "registered_as": register_as}
            except Exception as exc:  # pragma: no cover - depends on MLflow/skops version
                # Fall back to cloudpickle serialization and log the failure as a tag.
                try:
                    mlflow.sklearn.log_model(
                        sklearn_model,
                        name=model_artifact_name,
                        registered_model_name=register_as,
                        serialization_format="cloudpickle",
                    )
                    model_info = {"logged": True, "artifact": model_artifact_name, "registered_as": register_as, "format": "cloudpickle"}
                except Exception as exc2:  # pragma: no cover
                    mlflow.set_tag("model_log_error", f"{type(exc).__name__}: {str(exc)[:120]} | {str(exc2)[:120]}")
                    model_info = {"logged": False, "error": f"{type(exc).__name__}: {exc}"}
        run_id = run.info.run_id
        experiment_id = run.info.experiment_id
        artifact_uri = run.info.artifact_uri

    registered = None
    if register_as:
        try:
            client = MlflowClient()
            versions = client.search_model_versions(f"name='{register_as}'")
            if versions:
                latest = max(versions, key=lambda v: int(v.version))
                registered = {
                    "name": latest.name,
                    "version": str(latest.version),
                    "status": latest.status,
                    "run_id": latest.run_id,
                    "source": latest.source,
                }
            else:
                registered = {"name": register_as, "version": None, "error": "no versions found"}
        except Exception as exc:  # pragma: no cover
            registered = {"name": register_as, "error": f"{type(exc).__name__}: {exc}"}

    return {
        "name": name,
        "run_id": run_id,
        "experiment_id": experiment_id,
        "artifact_uri": artifact_uri,
        "tracking_uri": tracking_uri(),
        "logged_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": model_info,
        "registered": registered,
    }


def collect_runs(experiment_name: str = config.MLFLOW_EXPERIMENT) -> pd.DataFrame:
    """Return a tidy table of runs in the experiment (empty if unreachable)."""
    if not server_reachable():
        return pd.DataFrame()
    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri())
        runs = mlflow.search_runs(experiment_names=[experiment_name], order_by=["attributes.start_time DESC"])
        if runs.empty:
            return runs
        keep = {
            "tags.mlflow.runName": "run_name",
            "run_id": "run_id",
            "status": "status",
            "start_time": "started_at",
            "metrics.cold_route_rmse_mean": "cold_route_rmse",
            "metrics.cold_route_r2_mean": "cold_route_r2",
            "metrics.cold_cell_rmse_mean": "cold_cell_rmse",
            "metrics.holdout_accuracy": "holdout_accuracy",
            "metrics.holdout_macro_f1": "holdout_macro_f1",
            "metrics.test_hit_at_3": "test_hit_at_3",
            "metrics.test_ndcg_at_3": "test_ndcg_at_3",
        }
        cols = {k: v for k, v in keep.items() if k in runs.columns}
        out = runs[list(cols)].rename(columns=cols)
        return out
    except Exception:
        return pd.DataFrame()


def registry_summary(names: list[str] | None = None) -> list[dict]:
    """List registered model versions for the project's models."""
    if not server_reachable():
        return []
    names = names or ["voyage-flight-price-fallback", "voyage-gender-classifier"]
    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=tracking_uri())
        out = []
        for name in names:
            try:
                versions = client.search_model_versions(f"name='{name}'")
                for v in sorted(versions, key=lambda x: int(x.version)):
                    out.append(
                        {
                            "name": v.name,
                            "version": str(v.version),
                            "status": v.status,
                            "run_id": v.run_id,
                            "created": datetime.fromtimestamp(v.creation_timestamp / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        }
                    )
            except Exception:
                continue
        return out
    except Exception:
        return []
