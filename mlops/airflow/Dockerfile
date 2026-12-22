# Local Airflow image for running the training DAG once.
# It is not a production Airflow deployment. Steps: docs/MLOPS_WORKFLOW.md, section 6.
#
#   docker build -f mlops/airflow/Dockerfile -t voyage-airflow:local mlops/airflow
#
# The project folder is mounted at /opt/voyage, so the DAG, src/, data/ and models/ are
# the same files the local runner uses. Only the training libraries are added here.
FROM apache/airflow:slim-3.4.1-python3.13

RUN pip install --no-cache-dir \
    pandas==3.1.2 numpy==2.5.5 scikit-learn==1.10.0 scipy==1.18.1 joblib==1.6.0 pyarrow==26.0.1

ENV AIRFLOW__CORE__DAGS_FOLDER=/opt/voyage/mlops/dags \
    AIRFLOW__CORE__LOAD_EXAMPLES=False \
    AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_ALL_ADMINS=True
