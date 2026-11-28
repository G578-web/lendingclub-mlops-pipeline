CREATE USER airflow WITH PASSWORD 'airflow';
CREATE DATABASE airflow OWNER airflow;
GRANT ALL PRIVILEGES ON DATABASE airflow TO airflow;

CREATE USER mlflow WITH PASSWORD 'mlflow';
CREATE DATABASE mlflow OWNER mlflow;
GRANT ALL PRIVILEGES ON DATABASE mlflow TO mlflow;

-- Application database (POSTGRES_DB): the drift baseline written by the training
-- DAG. Created here so the Grafana drift dashboard can query it on a fresh stack
-- before the first training run. The training DAG and the API ORM also create it
-- idempotently, so this stays a single, authoritative definition.
CREATE TABLE IF NOT EXISTS training_stats (
    id SERIAL PRIMARY KEY,
    model_version VARCHAR(50) NOT NULL,
    feature_name VARCHAR(50) NOT NULL,
    feature_type VARCHAR(20) NOT NULL,
    category VARCHAR(50),
    mean DOUBLE PRECISION,
    std DOUBLE PRECISION,
    min DOUBLE PRECISION,
    max DOUBLE PRECISION,
    frequency DOUBLE PRECISION,
    created_at TIMESTAMP DEFAULT NOW()
);
