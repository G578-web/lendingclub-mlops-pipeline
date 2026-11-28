FROM python:3.12-slim

# curl is used by the container healthcheck; psycopg2 lets MLflow use the
# Postgres backend store for experiments and the model registry.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir mlflow==3.14.0 psycopg2-binary==2.9.10

EXPOSE 5000
