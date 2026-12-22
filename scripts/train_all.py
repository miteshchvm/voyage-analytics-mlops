"""Train, evaluate and package all three Voyage Analytics models.

Usage
-----
    python scripts/train_all.py                  # full run (MLflow if server is up)
    python scripts/train_all.py --no-mlflow      # skip MLflow tracking
    python scripts/train_all.py --permutations 50

Outputs
-------
    models/                      fitted models, metrics, metadata, examples, MLflow ledger
    mlflow/                      SQLite tracking DB + artifacts (when the server is used)

The script is deterministic (RANDOM_STATE = 42). It is called by the Airflow DAG
tasks through ``voyage.pipeline_tasks`` and can be run directly for local
reproducibility.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from voyage import classification, config, data, monitoring, recommender, regression, tracking  # noqa: E402

PACKAGES = [
    "pandas",
    "numpy",
    "scikit-learn",
    "scipy",
    "joblib",
    "matplotlib",
    "seaborn",
    "mlflow",
    "flask",
    "streamlit",
    "python-docx",
    "python-pptx",
    "pypdf",
    "playwright",
]


def _versions() -> dict:
    out = {}
    for pkg in PACKAGES:
        try:
            out[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, pd.Series):
        return value.to_dict()
    return str(value)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, default=_json_default)


def train_all(
    run_mlflow: bool = True,
    permutation_iters: int = 100,
    verbose: bool = True,
) -> dict:
    """Run the full training/evaluation/packaging pipeline and return the metadata."""
    t_start = time.time()
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def log(msg: str) -> None:
        if verbose:
            print(f"[train_all] {msg}", flush=True)

    # ------------------------------------------------------------------ data
    log("Loading data ...")
    users, flights, hotels = data.load_all()
    audit = data.data_audit(users, flights, hotels)
    write_json(config.MODELS_DIR / "data_audit.json", audit)
    log(f"Data loaded: users={len(users):,}, flights={len(flights):,}, hotels={len(hotels):,}")

    # ------------------------------------------------------- flight regression
    log("Evaluating flight-price models (5-fold cold-cell + 5-fold cold-route) ...")
    cells = regression.build_price_cells(flights)
    reg = regression.evaluate_regression(cells)
    reg["results"].to_csv(config.MODELS_DIR / "regression_metrics.csv", index=False)
    reg["overall"].to_csv(config.MODELS_DIR / "regression_overall_metrics.csv", index=False)
    oof_selected = reg["oof"][(reg["oof"]["protocol"] == "cold_route") & (reg["oof"]["model"] == regression.SELECTED_MODEL)].copy()
    oof_selected.to_csv(config.MODELS_DIR / "regression_oof_cold_route.csv", index=False)
    q05, q95 = regression.residual_interval(oof_selected, alpha=0.10)
    log(f"Selected fallback: {regression.SELECTED_MODEL}; cold-route residual interval q05={q05:.4f}, q95={q95:.4f}")

    sel_cell = reg["overall"].query("protocol == 'cold_cell' and model == @regression.SELECTED_MODEL").iloc[0].to_dict()
    sel_route = reg["overall"].query("protocol == 'cold_route' and model == @regression.SELECTED_MODEL").iloc[0].to_dict()
    sel_cell_folds = reg["results"].query("protocol == 'cold_cell' and model == @regression.SELECTED_MODEL").iloc[0].to_dict()
    sel_route_folds = reg["results"].query("protocol == 'cold_route' and model == @regression.SELECTED_MODEL").iloc[0].to_dict()

    log("Fitting final flight-price model on all 490 cells ...")
    price_metrics = {
        "cold_cell": {k: float(v) for k, v in sel_cell.items() if isinstance(v, (int, float, np.floating))},
        "cold_route": {k: float(v) for k, v in sel_route.items() if isinstance(v, (int, float, np.floating))},
        "cold_cell_folds": {"R2_mean": float(sel_cell_folds["R2_mean"]), "R2_sd": float(sel_cell_folds["R2_sd"]),
                            "RMSE_mean": float(sel_cell_folds["RMSE_mean"]), "RMSE_sd": float(sel_cell_folds["RMSE_sd"]),
                            "MAE_mean": float(sel_cell_folds["MAE_mean"]), "MAE_sd": float(sel_cell_folds["MAE_sd"])},
        "cold_route_folds": {"R2_mean": float(sel_route_folds["R2_mean"]), "R2_sd": float(sel_route_folds["R2_sd"]),
                             "RMSE_mean": float(sel_route_folds["RMSE_mean"]), "RMSE_sd": float(sel_route_folds["RMSE_sd"]),
                             "MAE_mean": float(sel_route_folds["MAE_mean"]), "MAE_sd": float(sel_route_folds["MAE_sd"])},
        "residual_q05": round(q05, 6),
        "residual_q95": round(q95, 6),
    }
    price_model = regression.fit_final_price_model(cells, (q05, q95), metrics=price_metrics)
    warm_check = regression.table_reconstruction_check(price_model)
    joblib.dump(price_model, config.MODELS_DIR / "flight_price_model.joblib")
    price_model.price_table.to_csv(config.MODELS_DIR / "flight_price_table.csv", index=False)
    price_model.route_table.to_csv(config.MODELS_DIR / "flight_route_table.csv", index=False)
    log(f"Warm-cell reconstruction: {warm_check['cells_checked']} cells, exact={warm_check['exact_match_pct']}%, max abs error={warm_check['max_abs_error']}")

    # --------------------------------------------------- gender classification
    log("Evaluating gender classifiers ...")
    gen = classification.evaluate_gender(users)
    gen["comparison"].to_csv(config.MODELS_DIR / "gender_metrics.csv", index=False)
    gen["cv"].to_csv(config.MODELS_DIR / "gender_cv_folds.csv", index=False)
    gen["per_class"].to_csv(config.MODELS_DIR / "gender_per_class.csv", index=False)
    gen["confusion"].to_csv(config.MODELS_DIR / "gender_confusion.csv")
    gen["holdout"].to_csv(config.MODELS_DIR / "gender_holdout_predictions.csv", index=False)
    log(
        "Gender holdout accuracy=%.4f macroF1=%.4f (majority=%.4f); CV acc=%.4f±%.4f"
        % (
            gen["comparison"].query("model == @classification.SELECTED_GENDER_MODEL")["accuracy"].iloc[0],
            gen["comparison"].query("model == @classification.SELECTED_GENDER_MODEL")["macro_f1"].iloc[0],
            gen["majority_baseline"],
            gen["cv_summary"]["accuracy_mean"],
            gen["cv_summary"]["accuracy_sd"],
        )
    )
    gender_metrics = {
        "holdout": gen["comparison"].query("model == @classification.SELECTED_GENDER_MODEL").iloc[0].to_dict(),
        "cv": gen["cv_summary"],
        "binary": gen["binary"],
        "majority_baseline": gen["majority_baseline"],
        "n_train": gen["n_train"],
        "n_test": gen["n_test"],
    }
    log("Fitting final gender classifier on all 1,340 users ...")
    gender_model = classification.fit_final_gender_model(users, metrics=gender_metrics)
    joblib.dump(gender_model, config.MODELS_DIR / "gender_model.joblib")

    # ------------------------------------------------------- hotel recommender
    log(f"Evaluating hotel recommender (grid + {permutation_iters} permutation shuffles) ...")
    interactions = recommender.prepare_interactions(hotels, users)
    rec = recommender.evaluate_recommender(interactions, permutation_iters=permutation_iters)
    rec["comparison"].to_csv(config.MODELS_DIR / "recommender_metrics.csv", index=False)
    rec["grid"].to_csv(config.MODELS_DIR / "recommender_grid.csv", index=False)
    rec["test_predictions"].to_csv(config.MODELS_DIR / "recommender_test_predictions.csv", index=False)
    rec["permutation_null"].to_csv(config.MODELS_DIR / "recommender_permutation_null.csv", index=False)
    rec_test = rec["comparison"].query("split == 'test' and method == 'Hybrid (selected)'").iloc[0].to_dict()
    rec_pop = rec["comparison"].query("split == 'test' and method == 'Popularity'").iloc[0].to_dict()
    log(
        "Recommender test Hit@3=%.4f (popularity %.4f), NDCG@3=%.4f; permutation p(Hit@3)=%.3f"
        % (rec_test["Hit@3"], rec_pop["Hit@3"], rec_test["NDCG@3"], rec["permutation"]["Hit@3"]["p_value"])
    )
    rec_metrics = {
        "selected_weights": rec["selected_weights"],
        "test": {k: float(v) for k, v in rec_test.items() if isinstance(v, (int, float, np.floating))},
        "popularity_test": {k: float(v) for k, v in rec_pop.items() if isinstance(v, (int, float, np.floating))},
        "validation_best": rec["grid"].iloc[0].to_dict(),
        "permutation": rec["permutation"],
        "mcnemar": rec["mcnemar"],
        "split_sizes": rec["split_sizes"],
    }
    log("Fitting final hotel recommender on all 40,552 bookings ...")
    rec_model = recommender.fit_final_recommender(interactions, users, weights=rec["selected_weights"], metrics=rec_metrics)
    joblib.dump(rec_model, config.MODELS_DIR / "hotel_recommender.joblib")

    # ------------------------------------------------------------- monitoring
    log("Running time-split drift check (reference: before 2022-01-01; current: 2022+) ...")
    drift = monitoring.drift_report(flights, hotels, split_date="2022-01-01")
    drift.to_csv(config.MODELS_DIR / "drift_report.csv", index=False)

    # ---------------------------------------------------------- examples
    log("Building reference prediction examples ...")
    table_sorted = price_model.price_table.sort_values(["from_city", "to_city", "flight_type", "agency"])
    known = table_sorted.iloc[0]
    known_route = str(known["route"])
    known_ft, known_ag = str(known["flight_type"]), str(known["agency"])
    existing_cells = set(
        zip(
            price_model.price_table["from_city"],
            price_model.price_table["to_city"],
            price_model.price_table["flight_type"],
            price_model.price_table["agency"],
        )
    )
    missing_combo = next(
        (
            (ft, ag)
            for ft in price_model.known_flight_types
            for ag in price_model.known_agencies
            if (str(known["from_city"]), str(known["to_city"]), ft, ag) not in existing_cells
        ),
        ("premium", "FlyingDrops"),
    )
    unseen_cell_ft, unseen_cell_ag = missing_combo
    cities = price_model.known_cities
    existing_routes = set(zip(price_model.route_table["from_city"], price_model.route_table["to_city"]))
    missing_routes = [(a, b) for a in cities for b in cities if a != b and (a, b) not in existing_routes]
    missing_route = missing_routes[0] if missing_routes else ("Recife (PE)", "Sao Paulo (SP)")
    # a route that exists in the table but whose (route, type, agency) cell does not
    examples = {
        "flight_price": {
            "known_cell": price_model.predict_one(str(known["from_city"]), str(known["to_city"]), known_ft, known_ag),
            "unseen_cell_known_route": price_model.predict_one(str(known["from_city"]), str(known["to_city"]), unseen_cell_ft, unseen_cell_ag),
            "unseen_route_fallback": price_model.predict_one(missing_route[0], missing_route[1], known_ft, known_ag, distance=620.0, time=1.61),
            "known_cell_request": {"from": str(known["from_city"]), "to": str(known["to_city"]), "flightType": known_ft, "agency": known_ag},
            "unseen_cell_request": {"from": str(known["from_city"]), "to": str(known["to_city"]), "flightType": unseen_cell_ft, "agency": unseen_cell_ag},
            "unseen_route_request": {"from": missing_route[0], "to": missing_route[1], "flightType": known_ft, "agency": known_ag, "distance": 620.0, "time": 1.61},
        },
        "gender": {
            "female_example": gender_model.predict("Wilma Mcinnis", "4You", 48),
            "male_example": gender_model.predict("Roy Braun", "4You", 21),
            "undisclosed_example": gender_model.predict("Alex Morgan", "Acme Factory", 35),
            "requests": [
                {"name": "Wilma Mcinnis", "company": "4You", "age": 48},
                {"name": "Roy Braun", "company": "4You", "age": 21},
                {"name": "Alex Morgan", "company": "Acme Factory", "age": 35},
            ],
        },
        "hotel_recommendation": {
            "example_user": 0,
            "top_k": 5,
            "response": rec_model.recommend(0, top_k=5),
        },
        "missing_routes": [list(r) for r in missing_routes],
    }
    write_json(config.MODELS_DIR / "prediction_examples.json", examples)

    # ------------------------------------------------------------ MLflow runs
    mlflow_info = {"enabled": False, "reason": "skipped by --no-mlflow"}
    runs_meta: list[dict] = []
    registry_meta: list[dict] = []
    if run_mlflow:
        if tracking.server_reachable():
            try:
                exp_id, uri = tracking.setup_mlflow()
                log(f"MLflow connected: {uri} (experiment {exp_id})")
                base_tags = {"dataset_sha256_flights": audit["files"].get(config.FLIGHTS_FILE, {}).get("sha256", "")}
                # comparison runs (metrics only)
                for key in ["hgb_full", "rf_full", "gbr_full"]:
                    row = reg["results"].query("protocol == 'cold_route' and model == @key").iloc[0]
                    row_c = reg["results"].query("protocol == 'cold_cell' and model == @key").iloc[0]
                    runs_meta.append(
                        tracking.log_run(
                            name=f"flight-price-{key}",
                            params={"model_key": key, "target": regression.TARGET, "features": regression.PRICE_MODELS[key]["features"], "protocol": "5-fold cold-cell + 5-fold cold-route"},
                            metrics={
                                "cold_cell_r2_mean": row_c["R2_mean"],
                                "cold_cell_rmse_mean": row_c["RMSE_mean"],
                                "cold_route_r2_mean": row["R2_mean"],
                                "cold_route_rmse_mean": row["RMSE_mean"],
                                "cold_route_mae_mean": row["MAE_mean"],
                            },
                            tags={**base_tags, "stage": "comparison"},
                        )
                    )
                # selected flight-price run with sklearn model + registry
                runs_meta.append(
                    tracking.log_run(
                        name="flight-price-ridge",
                        params={
                            "model_key": regression.SELECTED_MODEL,
                            "alpha": 1.0,
                            "target": regression.TARGET,
                            "features": regression.PRICE_FEATURES,
                            "cold_cell_folds": 5,
                            "cold_route_folds": 5,
                            "warm_table_cells": int(len(price_model.price_table)),
                            "residual_q05": q05,
                            "residual_q95": q95,
                        },
                        metrics={
                            "cold_cell_r2_mean": sel_cell_folds["R2_mean"],
                            "cold_cell_rmse_mean": sel_cell_folds["RMSE_mean"],
                            "cold_cell_mae_mean": sel_cell_folds["MAE_mean"],
                            "cold_route_r2_mean": sel_route_folds["R2_mean"],
                            "cold_route_rmse_mean": sel_route_folds["RMSE_mean"],
                            "cold_route_mae_mean": sel_route_folds["MAE_mean"],
                            "cold_route_r2_oof": sel_route["R2"],
                            "cold_route_rmse_oof": sel_route["RMSE"],
                            "cold_route_mae_oof": sel_route["MAE"],
                            "warm_cells_exact_pct": warm_check["exact_match_pct"],
                        },
                        artifacts=[
                            config.MODELS_DIR / "flight_price_model.joblib",
                            config.MODELS_DIR / "flight_price_table.csv",
                            config.MODELS_DIR / "flight_route_table.csv",
                            config.MODELS_DIR / "regression_metrics.csv",
                            config.MODELS_DIR / "regression_overall_metrics.csv",
                        ],
                        tags={**base_tags, "stage": "production-candidate", "artifact_kind": "hybrid table + ridge fallback"},
                        sklearn_model=price_model.pipeline,
                        register_as="voyage-flight-price-fallback",
                    )
                )
                # gender run
                g_row = gen["comparison"].query("model == @classification.SELECTED_GENDER_MODEL").iloc[0]
                runs_meta.append(
                    tracking.log_run(
                        name="gender-classifier",
                        params={
                            "model_key": classification.SELECTED_GENDER_MODEL,
                            "C": 4.0,
                            "class_weight": "balanced",
                            "vectorizer": "char_wb(2,4), min_df=2, sublinear_tf",
                            "features": ["first_name", "company", "age"],
                            "classes": classification.GENDER_LABELS,
                        },
                        metrics={
                            "holdout_accuracy": g_row["accuracy"],
                            "holdout_macro_f1": g_row["macro_f1"],
                            "holdout_weighted_f1": g_row["weighted_f1"],
                            "cv_accuracy_mean": gen["cv_summary"]["accuracy_mean"],
                            "cv_accuracy_sd": gen["cv_summary"]["accuracy_sd"],
                            "cv_macro_f1_mean": gen["cv_summary"]["macro_f1_mean"],
                            "binary_holdout_accuracy": gen["binary"]["accuracy"],
                            "binary_macro_f1": gen["binary"]["macro_f1"],
                            "majority_baseline": gen["majority_baseline"],
                        },
                        artifacts=[
                            config.MODELS_DIR / "gender_model.joblib",
                            config.MODELS_DIR / "gender_metrics.csv",
                            config.MODELS_DIR / "gender_per_class.csv",
                            config.MODELS_DIR / "gender_confusion.csv",
                            config.MODELS_DIR / "gender_holdout_predictions.csv",
                        ],
                        tags={"stage": "production-candidate", "note": "name-based proxy; ethical caveat documented"},
                        sklearn_model=gender_model.pipeline,
                        register_as="voyage-gender-classifier",
                    )
                )
                # recommender run (custom ranker: artifact + metrics, no sklearn flavor)
                runs_meta.append(
                    tracking.log_run(
                        name="hotel-recommender",
                        params={
                            "model_key": "hybrid",
                            "weights": rec["selected_weights"],
                            "alpha_user": recommender.ALPHA_USER,
                            "hotels": len(recommender.HOTELS),
                            "validation_users": rec["split_sizes"]["valid_users"],
                            "test_users": rec["split_sizes"]["test_users"],
                        },
                        metrics={
                            "test_hit_at_1": rec_test["Hit@1"],
                            "test_hit_at_3": rec_test["Hit@3"],
                            "test_mrr_at_3": rec_test["MRR@3"],
                            "test_ndcg_at_3": rec_test["NDCG@3"],
                            "test_coverage_at_3": rec_test["Coverage@3"],
                            "popularity_hit_at_3": rec_pop["Hit@3"],
                            "permutation_p_hit_at_3": rec["permutation"]["Hit@3"]["p_value"],
                            "mcnemar_p_hit_at_3": rec["mcnemar"]["p_value"],
                        },
                        artifacts=[
                            config.MODELS_DIR / "hotel_recommender.joblib",
                            config.MODELS_DIR / "recommender_metrics.csv",
                            config.MODELS_DIR / "recommender_grid.csv",
                            config.MODELS_DIR / "recommender_test_predictions.csv",
                        ],
                        tags={"stage": "production-candidate", "note": "custom hybrid ranker; tracked as artifact (not a sklearn flavor)"},
                    )
                )
                runs_df = tracking.collect_runs()
                runs_df.to_csv(config.MODELS_DIR / "mlflow_runs.csv", index=False)
                registry_meta = tracking.registry_summary(["voyage-flight-price-fallback", "voyage-gender-classifier"])
                mlflow_info = {
                    "enabled": True,
                    "tracking_uri": tracking.tracking_uri(),
                    "experiment": config.MLFLOW_EXPERIMENT,
                    "experiment_id": exp_id,
                    "runs": runs_meta,
                    "registered_models": registry_meta,
                    "ui_url": f"{tracking.tracking_uri()}/#/experiments/{exp_id}",
                }
                write_json(config.MODELS_DIR / "mlflow_runs.json", mlflow_info)
                log(f"MLflow: logged {len(runs_meta)} runs; registry versions={len(registry_meta)}")
            except Exception as exc:  # pragma: no cover - defensive
                mlflow_info = {"enabled": False, "reason": f"MLflow error: {type(exc).__name__}: {exc}"}
                log(f"WARNING: MLflow logging failed: {mlflow_info['reason']}")
        else:
            mlflow_info = {
                "enabled": False,
                "reason": f"MLflow server not reachable at {tracking.tracking_uri()}",
                "how_to_start": "mlflow server --backend-store-uri sqlite:///mlflow/mlflow.db --artifacts-destination mlflow/artifacts --port 5000",
            }
            log(f"WARNING: MLflow skipped, {mlflow_info['reason']}")
    write_json(config.MODELS_DIR / "mlflow_runs.json", mlflow_info)

    # ------------------------------------------------------------- metadata
    finished_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    metadata = {
        "project": {
            "title": config.PROJECT_TITLE,
            "module": config.MODULE,
            "project_id": config.PROJECT_ID,
            "author": config.AUTHOR,
            "date": config.DATE,
            "github": config.GITHUB_URL,
            "video_placeholder": config.VIDEO_PLACEHOLDER,
            "model_version": config.MODEL_VERSION,
        },
        "trained_at": started_at,
        "finished_at": finished_at,
        "duration_seconds": round(time.time() - t_start, 1),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": _versions(),
        },
        "data": {
            "files": audit["files"],
            "rows": {"users": audit["users"]["rows"], "flights": audit["flights"]["rows"], "hotels": audit["hotels"]["rows"]},
            "date_ranges": {
                "flights": [audit["flights"]["date_min"], audit["flights"]["date_max"]],
                "hotels": [audit["hotels"]["date_min"], audit["hotels"]["date_max"]],
            },
            "price_cells": audit["flights"]["price_table_cells"],
            "price_cells_with_variation": audit["flights"]["cells_with_price_variation"],
            "currency_note": config.CURRENCY_NOTE,
        },
        "flight_price": {
            "model_key": regression.SELECTED_MODEL,
            "model_type": "Ridge regression on log(price) with one-hot route/city/cabin/agency and scaled log distance/time; exact price-table lookup for known cells",
            "features": regression.PRICE_FEATURES,
            "target": regression.TARGET,
            "alpha": 1.0,
            "n_cells": int(len(price_model.price_table)),
            "n_routes": int(len(price_model.route_table)),
            "coverage": price_model.coverage(),
            "metrics": price_metrics,
            "warm_table_check": warm_check,
            "cold_route_model_comparison": reg["results"].query("protocol == 'cold_route'").round(4).to_dict(orient="records"),
            "cold_cell_model_comparison": reg["results"].query("protocol == 'cold_cell'").round(4).to_dict(orient="records"),
            "selected_model_version": config.MODEL_VERSION,
        },
        "gender_classification": {
            "model_key": classification.SELECTED_GENDER_MODEL,
            "model_type": "TF-IDF character n-grams on first name + one-hot company + scaled age → logistic regression (C=4, class_weight=balanced)",
            "classes": classification.GENDER_LABELS,
            "n_users": int(len(users)),
            "metrics": gender_metrics,
            "caveat": classification.CAVEAT,
            "model_version": config.MODEL_VERSION,
        },
        "hotel_recommendation": {
            "model_key": "hybrid",
            "model_type": "weighted blend of user-history prior, popularity prior and company prior with company-eligibility mask",
            "hotels": recommender.HOTELS,
            "weights": rec["selected_weights"],
            "alpha_user": recommender.ALPHA_USER,
            "metrics": rec_metrics,
            "caveat": recommender.CAVEAT,
            "model_version": config.MODEL_VERSION,
        },
        "monitoring": {
            "drift_report": drift.round(4).to_dict(orient="records"),
            "drift_split_date": "2022-01-01",
            "prediction_log_file": f"logs/{config.PREDICTION_LOG_FILE}",
        },
        "mlflow": mlflow_info,
        "artifacts": {
            "flight_price_model": "models/flight_price_model.joblib",
            "flight_price_table": "models/flight_price_table.csv",
            "flight_route_table": "models/flight_route_table.csv",
            "gender_model": "models/gender_model.joblib",
            "hotel_recommender": "models/hotel_recommender.joblib",
            "prediction_examples": "models/prediction_examples.json",
            "data_audit": "models/data_audit.json",
        },
        "reproduce": "python scripts/train_all.py",
    }
    write_json(config.MODELS_DIR / "model_metadata.json", metadata)
    log(f"Done in {metadata['duration_seconds']}s. Metadata written to models/model_metadata.json")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and package all Voyage Analytics models.")
    parser.add_argument("--no-mlflow", action="store_true", help="Skip MLflow logging.")
    parser.add_argument("--permutations", type=int, default=100, help="Permutation shuffles for the recommender test.")
    args = parser.parse_args()
    train_all(run_mlflow=not args.no_mlflow, permutation_iters=args.permutations)


if __name__ == "__main__":
    main()
