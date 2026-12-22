"""Airflow DAG: Voyage Analytics nightly training and promotion pipeline.

Schedule
--------
Daily at 02:00 UTC (``0 2 * * *``); manual trigger supported; catchup disabled.

Tasks
-----
1. ``ingest_data``: confirm source files and record SHA-256 hashes.
2. ``validate_data``: run the audit and enforce data contracts (rows, missing values, linkage, deterministic price cells, hotel totals).
3. ``train_models``: evaluate, fit and package the flight-price, gender and recommender models; log to MLflow when reachable.
4. ``evaluate_and_promote``: apply quality gates and write ``models/promotion_report.json`` (decision: promote / hold).
5. ``notify``: runs last whatever happened, records the outcome, optionally POSTs to
                              ``VOYAGE_NOTIFY_WEBHOOK``, then fails the run unless the decision is ``promote``.

The task bodies live in ``src/voyage/pipeline_tasks.py`` so the same code can be
executed locally with ``python scripts/run_pipeline.py`` (no Airflow needed).
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from voyage import config, pipeline_tasks  # noqa: E402

DAG_ID = "voyage_training_pipeline"
SCHEDULE = "0 2 * * *"
START_DATE = datetime(2026, 12, 1)
TASK_ORDER = ["ingest_data", "validate_data", "train_models", "evaluate_and_promote", "notify"]

try:  # Airflow is optional: the module can be inspected/tested without it installed.
    try:
        from airflow.sdk import dag, task  # Airflow 3.x public authoring interface
    except ImportError:
        from airflow.decorators import dag, task  # Airflow 2.x
    from airflow.exceptions import AirflowException

    AIRFLOW_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only when Airflow is absent
    AIRFLOW_AVAILABLE = False
    dag = None
    task = None
    AirflowException = RuntimeError


DOC_MD = """
## Voyage Analytics training pipeline

Nightly orchestration for the Module 9 MLOps capstone:

```
ingest_data -> validate_data -> train_models -> evaluate_and_promote -> notify
```

- **Data contracts:** row counts, no missing/duplicate rows, 100% travelCode/user linkage,
  price constant within every (route, cabin, agency) cell, `total = days x price`.
- **Training:** flight-price (price table + Ridge fallback), gender classifier and hybrid
  hotel recommender; MLflow tracking/registry is used automatically when the tracking
  server is reachable.
- **Promotion gate:** cold-route RMSE <= 150 and R^2 >= 0.80; cold-cell R^2 >= 0.95;
  warm cells 100% exact; gender holdout accuracy >= 0.50 and macro-F1 >= 0.50;
  recommender Hit@3 >= popularity. The result is written to `models/promotion_report.json`.
- **Alerting:** set `VOYAGE_NOTIFY_WEBHOOK` to POST the outcome to Slack/Teams/PagerDuty.

The same task functions can be run without Airflow: `python scripts/run_pipeline.py`.
"""


if AIRFLOW_AVAILABLE:

    @task(task_id="ingest_data", retries=1)
    def ingest_task() -> dict:
        return pipeline_tasks.ingest_data()

    @task(task_id="validate_data", retries=0)
    def validate_task(ingest: dict) -> dict:
        return pipeline_tasks.validate_data(ingest)

    @task(task_id="train_models", execution_timeout=timedelta(minutes=45), retries=1)
    def train_task(validated: dict) -> dict:
        permutations = int(os.environ.get("VOYAGE_PERMUTATIONS", "100"))
        return pipeline_tasks.train_models(run_mlflow=True, permutation_iters=permutations)

    @task(task_id="evaluate_and_promote", retries=0)
    def promote_task(training: dict) -> dict:
        report = pipeline_tasks.evaluate_and_promote(training)
        return report

    @task(task_id="notify", trigger_rule="all_done", retries=0)
    def notify_task(promotion: dict | None = None) -> dict:
        # ``promotion`` is this run's XCom. It is None when an upstream task failed, so a
        # report file left by an earlier run can never be announced as today's result.
        decision = promotion or {"decision": "failed", "failed_checks": ["pipeline_error_before_promotion"], "observed": {}}
        outcome = pipeline_tasks.notify(decision)
        if outcome["decision"] != "promote":
            # The run state follows this last task: fail it so a held or broken run is red.
            raise AirflowException(f"Run not promoted: {outcome['decision']} {outcome['failed_checks']}")
        return outcome

    @dag(
        dag_id=DAG_ID,
        description="Voyage Analytics: ingest -> validate -> train -> promote -> notify",
        schedule=SCHEDULE,
        start_date=START_DATE,
        catchup=False,
        max_active_runs=1,
        default_args={
            "owner": config.AUTHOR,
            "depends_on_past": False,
            "retries": 1,
            "retry_delay": timedelta(minutes=5),
            "email_on_failure": False,
        },
        tags=["voyage-analytics", "mlops", "training", "module-09"],
        doc_md=DOC_MD,
    )
    def voyage_training_pipeline():
        ingested = ingest_task()
        validated = validate_task(ingested)
        trained = train_task(validated)
        promoted = promote_task(trained)
        notify_task(promoted)

    voyage_training_pipeline()


if __name__ == "__main__":  # pragma: no cover
    if AIRFLOW_AVAILABLE:
        print(f"Airflow DAG '{DAG_ID}' defined with tasks: {' -> '.join(TASK_ORDER)}")
    else:
        print("Apache Airflow is not installed in this environment.")
        print(f"DAG '{DAG_ID}' would run: {' -> '.join(TASK_ORDER)}")
        print("Run the same workflow locally with: python scripts/run_pipeline.py")
