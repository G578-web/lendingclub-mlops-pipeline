# LendingClub Risk ML Pipeline

*Group project.*

End-to-end Machine Learning pipeline for predicting loan defaults. Uses a containerized microservices architecture with automated data ingestion, validation, prediction, and monitoring.

## Architecture

| Service | Description | Port |
|---------|-------------|------|
| **FastAPI** | ML model serving, predictions, and history API | `8000` |
| **Streamlit** | Web UI for single/batch predictions and history | `8501` |
| **PostgreSQL** | Stores predictions, ingestion stats, and metadata | `5432` |
| **Airflow** | Orchestrates ingestion and prediction DAGs | `8080` |
| **Grafana** | Data quality and drift monitoring dashboards | `3000` |
| **MLflow** | Model registry and experiment tracking | `5001` |
| **Nginx** | Serves Great Expectations data quality reports | `8081` |

## Project Structure

```
/model_service     FastAPI backend and ML model (model.pkl)
/webapp            Streamlit frontend (predict, batch, history)
/dags              Airflow DAGs (ingestion_dag, prediction_dag, training_dag)
/scripts           Data preparation and error injection utilities
/data              raw_data/, good_data/, bad_data/, archived_data/
/grafana           Dashboard and alert provisioning, datasource configs
/ge_data_docs      Great Expectations validation reports
mlflow.Dockerfile  MLflow tracking server image
init.sql           Database initialization (app tables + Airflow/MLflow DBs)
```

## DAGs

- **ingestion_dag** (every 1 min): Reads CSVs from `raw_data/`, validates with Great Expectations, saves stats to DB, sends alerts on medium/high error rates, splits into `good_data/` and `bad_data/`.
- **prediction_dag** (every 2 min): Picks up newly validated files from `good_data/`, sends them to the model API in a single batch prediction call, and stores the results in the database. Files stay in `good_data/`; the training DAG archives them to `archived_data/` after a successful model promotion.
- **training_dag** (scheduled): Retrains the model on accumulated `good_data`, logs metrics and the model to MLflow, and evaluates the candidate against the current champion on accuracy and inference time. If it passes, the candidate is promoted via the MLflow `@champion` alias, the API hot-reloads it through `/reload-model`, and the used files are archived to `archived_data/`. If it fails, the comparison is logged and an alert is sent to the ML Alerts Teams channel.

## How to Run

### Prerequisites
- Docker and Docker Compose v2

### Setup

1. **Create `.env`** from the example:
   ```bash
   cp .env.example .env
   ```

2. **Generate Airflow keys** and replace the placeholders in `.env`:
   ```bash
   # Fernet key (32 bytes, base64)
   python3 -c "import base64, os; print(base64.urlsafe_b64encode(os.urandom(32)).decode())"

   # Secret key (64 bytes, base64)
   python3 -c "import base64, os; print(base64.urlsafe_b64encode(os.urandom(64)).decode())"
   ```

3. **Start the stack:**
   ```bash
   docker compose up --build -d
   ```

4. **Check the Airflow admin password** (auto-generated on first boot):
   ```bash
   docker logs dsp_airflow_api_server 2>&1 | grep "Password for user"
   ```

### Access the Services

| Service | URL |
|---------|-----|
| Streamlit UI | http://localhost:8501 |
| FastAPI Docs | http://localhost:8000/docs |
| Airflow UI | http://localhost:8080 |
| MLflow UI | http://localhost:5001 |
| Grafana | http://localhost:3000 (admin/admin) |
| GE Reports | http://localhost:8081 |

## Scripts

These are manual CLI utilities, not automated:

- **`scripts/prepare_data_and_model.py`** — Trains the model and generates initial seed batches from raw loan data. Run once during initial setup.
- **`scripts/split_data.py`** — Splits a dataset into files of **exactly 10 rows each** in `raw_data/`. Takes the dataset path, the `raw_data` folder, and the number of files to generate: `python scripts/split_data.py data/inference.csv data/raw_data 30`.
- **`scripts/inject_errors.py`** — Injects errors (null, wrong type, out-of-range, outlier, invalid category, format, swap, duplicate, missing column) into a CSV with configurable per-type probabilities. Produces a corrupted dataset to feed the splitter.
- **`scripts/generate_demo_batches.py`** — Convenience helper that builds a mixed clean/low/medium/high/schema set of demo batches from `good_data/` in one step.

### Demo Run

After the stack is up and the seed batches have been processed:
```bash
python3 scripts/generate_demo_batches.py
```
This populates `data/raw_data/` with 30 batches. The ingestion DAG processes one per minute.

## Stopping

```bash
# Stop containers (keep data)
docker compose down

# Full reset (wipe database and volumes)
docker compose down -v
```
