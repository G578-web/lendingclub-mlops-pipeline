FROM apache/airflow:3.1.8-python3.12

USER airflow

RUN pip install --no-cache-dir \
    requests \
    pandas \
    psycopg2-binary \
    great_expectations \
    apache-airflow-providers-postgres \
    scikit-learn==1.6.1 \
    mlflow==3.14.0

COPY --chown=airflow:root dags/ /opt/airflow/dags/
