"""Voyage Analytics: reusable MLOps package for the Module 9 capstone.

Public modules
--------------
- ``voyage.config``       project paths, constants and metadata
- ``voyage.data``         loading, auditing and preparing the travel datasets
- ``voyage.plotting``     shared Matplotlib theme and figure helpers
- ``voyage.regression``   flight-price model (price table + cold-route fallback)
- ``voyage.classification`` gender classifier
- ``voyage.recommender``  hybrid hotel recommender
- ``voyage.monitoring``   PSI drift checks and prediction-log summaries
- ``voyage.tracking``     MLflow experiment tracking and model registry helpers
- ``voyage.pipeline_tasks`` task functions shared by the Airflow DAG and local runner
"""

__version__ = "1.0.0"
