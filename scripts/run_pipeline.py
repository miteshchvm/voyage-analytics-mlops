"""Run the Voyage training workflow locally, without Airflow.

Executes the exact same task functions as ``mlops/dags/voyage_training_dag.py``:

    ingest_data -> validate_data -> train_models -> evaluate_and_promote -> notify

This is how the pipeline is verified on a Windows workstation where Airflow's
POSIX-only scheduler is unavailable. Use the Airflow DAG on Linux/WSL/Docker.

Usage
-----
    python scripts/run_pipeline.py                 # full pipeline (trains models)
    python scripts/run_pipeline.py --skip-train    # re-run the gates/notify on existing artifacts
    python scripts/run_pipeline.py --no-mlflow     # skip MLflow logging
    python scripts/run_pipeline.py --permutations 50
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from voyage import pipeline_tasks  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Local runner for the Voyage Analytics Airflow DAG.")
    parser.add_argument("--skip-train", action="store_true", help="Reuse existing models; only run ingest, validate, gate and notify.")
    parser.add_argument("--no-mlflow", action="store_true", help="Skip MLflow logging.")
    parser.add_argument("--permutations", type=int, default=100, help="Permutation shuffles for the recommender test.")
    args = parser.parse_args()

    t0 = time.time()
    print("== Voyage training pipeline (local runner) ==", flush=True)
    ingested = pipeline_tasks.ingest_data()
    print(f"[1/5] ingest_data       files={list(ingested['files'].keys())}", flush=True)
    validated = pipeline_tasks.validate_data(ingested)
    print(f"[2/5] validate_data     passed={validated['passed']} checks={sum(validated['checks'].values())}/{len(validated['checks'])} price_cells={validated['price_cells']}", flush=True)

    if args.skip_train:
        if not (PROJECT_ROOT / "models" / "model_metadata.json").exists():
            print("ERROR: --skip-train requires existing models/model_metadata.json", flush=True)
            return 2
        print("[3/5] train_models      skipped (--skip-train); using existing artifacts", flush=True)
        training = None
    else:
        training = pipeline_tasks.train_models(run_mlflow=not args.no_mlflow, permutation_iters=args.permutations)
        f, g, r = training["flight"], training["gender"], training["recommender"]
        print(
            f"[3/5] train_models      flight cold-route RMSE={f['cold_route_rmse_mean']:.2f} R2={f['cold_route_r2_mean']:.4f} | "
            f"gender acc={g['holdout_accuracy']:.4f} | rec Hit@3={r['test_hit_at_3']:.4f} (pop {r['popularity_hit_at_3']:.4f})",
            flush=True,
        )

    decision = pipeline_tasks.evaluate_and_promote(training)
    print(f"[4/5] evaluate_and_promote  decision={decision['decision']} failed={decision['failed_checks']}", flush=True)
    for name, ok in decision["checks"].items():
        print(f"        {'PASS' if ok else 'FAIL'}  {name}", flush=True)

    notified = pipeline_tasks.notify(decision)
    print(f"[5/5] notify            recorded in logs/pipeline_run.json (webhook: {notified.get('webhook')})", flush=True)
    print(f"Pipeline finished in {time.time() - t0:.1f}s, decision: {decision['decision']}", flush=True)
    return 0 if decision["decision"] == "promote" else 1


if __name__ == "__main__":
    raise SystemExit(main())
