import logging
import os
import shutil
import time
from datetime import timedelta

import pandas as pd
import pendulum
import requests
from airflow.exceptions import AirflowSkipException
from airflow.providers.postgres.hooks.postgres import PostgresHook
from airflow.sdk import dag, task

DATA_DIR = "/opt/airflow/data"
GOOD_DATA_DIR = os.path.join(DATA_DIR, "good_data")
ARCHIVED_DATA_DIR = os.path.join(DATA_DIR, "archived_data")
TRAINING_DATA = os.path.join(DATA_DIR, "training_data.csv")        # labeled seed set
INCOMING_DATA_DIR = os.path.join(DATA_DIR, "incoming_data")        # pending labeled increments
CONSUMED_DATA_DIR = os.path.join(INCOMING_DATA_DIR, "consumed")    # increments already folded in

FEATURES = ["loan_amnt", "term", "int_rate", "annual_inc", "dti"]
NUMERIC_FEATURES = ["loan_amnt", "int_rate", "annual_inc", "dti"]
TARGET = "loan_status"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "loan_default_model")
EXPERIMENT = "loan_default_training"
API_URL = os.getenv("API_URL", "http://api:8000")
ML_ALERTS_WEBHOOK_URL = os.getenv("ML_ALERTS_WEBHOOK_URL", "")

# Promote only when enough new data has arrived and the candidate is good enough.
MIN_NEW_FILES = int(os.getenv("TRAINING_MIN_NEW_FILES", "3"))
INFERENCE_TIME_THRESHOLD = float(os.getenv("INFERENCE_TIME_THRESHOLD", "1.0"))
TEST_SIZE = 0.2
SPLIT_SEED = 42


def _load_training_frame() -> pd.DataFrame:
    """Build the labeled training set: the seed plus every consumed increment.

    The row order is deterministic (seed first, then increments sorted by name)
    so train_model and evaluate_candidate produce the same train/test split.
    """
    frames = [pd.read_csv(TRAINING_DATA)]
    if os.path.isdir(CONSUMED_DATA_DIR):
        for name in sorted(os.listdir(CONSUMED_DATA_DIR)):
            if name.endswith(".csv"):
                frames.append(pd.read_csv(os.path.join(CONSUMED_DATA_DIR, name)))
    return pd.concat(frames, ignore_index=True)


def _rejection_reason(evaluation: dict) -> str:
    if not evaluation["time_ok"]:
        return (f"inference time {evaluation['inference_time']:.3f}s exceeds "
                f"threshold {INFERENCE_TIME_THRESHOLD}s")
    return (f"candidate accuracy {evaluation['candidate_acc']:.3f} "
            f"< champion {evaluation['champion_acc']:.3f}")


def _send_ml_alert(reason: str, evaluation: dict) -> None:
    logging.warning("ML ALERT: candidate not promoted - %s", reason)
    if not ML_ALERTS_WEBHOOK_URL:
        return
    champion_acc = evaluation["champion_acc"]
    payload = {
        "@type": "MessageCard",
        "summary": "ML Alert - candidate not promoted",
        "themeColor": "FFA500",
        "sections": [{
            "activityTitle": "ML Alert: candidate model not promoted",
            "facts": [
                {"name": "Candidate version", "value": str(evaluation["candidate_version"])},
                {"name": "Reason", "value": reason},
                {"name": "Candidate accuracy", "value": f"{evaluation['candidate_acc']:.3f}"},
                {"name": "Champion accuracy",
                 "value": f"{champion_acc:.3f}" if champion_acc is not None else "n/a"},
            ],
        }],
    }
    try:
        requests.post(ML_ALERTS_WEBHOOK_URL, json=payload, timeout=10)
    except Exception as exc:
        logging.error("Failed to send ML alert: %s", exc)


@dag(
    dag_id="training_dag",
    description="Retrain the model, evaluate against the champion, and promote",
    tags=["dsp", "training"],
    schedule=timedelta(minutes=10),
    start_date=pendulum.today("UTC"),
    catchup=False,
    max_active_runs=1,
)
def training_dag():

    @task
    def load_data() -> dict:
        """Proceed only if enough new files have accumulated in good_data, then
        fold the next labeled increment into the training set so each retrain
        actually sees new data (good_data itself is unlabeled inference data)."""
        files = []
        if os.path.isdir(GOOD_DATA_DIR):
            files = [f for f in os.listdir(GOOD_DATA_DIR) if f.endswith(".csv")]
        if len(files) < MIN_NEW_FILES:
            raise AirflowSkipException(
                f"Only {len(files)} new file(s) in good_data (need {MIN_NEW_FILES})"
            )
        if not os.path.exists(TRAINING_DATA):
            raise AirflowSkipException(f"Training seed not found: {TRAINING_DATA}")

        pending = []
        if os.path.isdir(INCOMING_DATA_DIR):
            pending = sorted(
                f for f in os.listdir(INCOMING_DATA_DIR)
                if f.endswith(".csv")
                and os.path.isfile(os.path.join(INCOMING_DATA_DIR, f))
            )
        consumed = None
        if pending:
            os.makedirs(CONSUMED_DATA_DIR, exist_ok=True)
            consumed = pending[0]
            shutil.move(
                os.path.join(INCOMING_DATA_DIR, consumed),
                os.path.join(CONSUMED_DATA_DIR, consumed),
            )
            logging.info("Folded labeled increment %s into the training set", consumed)
        else:
            logging.info("No pending labeled increments; training on the current set")

        n_rows = len(_load_training_frame())
        logging.info("Enough new data (%d good_data files); training on %d labeled rows",
                     len(files), n_rows)
        return {"new_files": sorted(files), "consumed_increment": consumed}

    @task
    def train_model(load_info: dict) -> dict:
        import mlflow
        from mlflow import MlflowClient
        from mlflow.sklearn import log_model
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score
        from sklearn.model_selection import train_test_split

        df = _load_training_frame()
        X, y = df[FEATURES], df[TARGET]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=y
        )
        model = RandomForestClassifier(
            n_estimators=200, max_depth=15, class_weight="balanced", random_state=SPLIT_SEED
        )
        model.fit(X_train, y_train)
        accuracy = float(accuracy_score(y_test, model.predict(X_test)))

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run() as run:
            mlflow.log_params({"n_estimators": 200, "max_depth": 15, "n_rows": len(df)})
            mlflow.log_metric("test_accuracy", accuracy)
            log_model(model, artifact_path="model", registered_model_name=MODEL_NAME)
            run_id = run.info.run_id

        client = MlflowClient()
        version = str(max(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'")))
        logging.info("Trained candidate v%s (accuracy %.3f, run %s)", version, accuracy, run_id)
        return {"candidate_version": version, "run_id": run_id, "test_accuracy": accuracy}

    @task
    def save_training_stats(train_info: dict) -> None:
        """Write the per-feature training distribution (drift baseline) to the DB."""
        version = train_info["candidate_version"]
        df = _load_training_frame()
        hook = PostgresHook(postgres_conn_id="app_db")
        hook.run("""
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
            )
        """)
        for col in NUMERIC_FEATURES:
            s = pd.to_numeric(df[col], errors="coerce")
            hook.run(
                "INSERT INTO training_stats "
                "(model_version, feature_name, feature_type, mean, std, min, max, created_at) "
                "VALUES (%s,%s,'numerical',%s,%s,%s,%s,NOW())",
                parameters=(version, col, float(s.mean()), float(s.std()),
                            float(s.min()), float(s.max())),
            )
        for category, frequency in df["term"].value_counts(normalize=True).items():
            hook.run(
                "INSERT INTO training_stats "
                "(model_version, feature_name, feature_type, category, frequency, created_at) "
                "VALUES (%s,'term','categorical',%s,%s,NOW())",
                parameters=(version, str(category), float(frequency)),
            )
        logging.info("Saved training stats baseline for model version %s", version)

    @task
    def evaluate_candidate(train_info: dict) -> dict:
        """Compare candidate vs champion on the same held-out test set + inference time."""
        import mlflow
        from mlflow import MlflowClient
        from mlflow.sklearn import load_model
        from sklearn.metrics import accuracy_score
        from sklearn.model_selection import train_test_split

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        version = train_info["candidate_version"]
        df = _load_training_frame()
        X, y = df[FEATURES], df[TARGET]
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=y
        )

        candidate = load_model(f"models:/{MODEL_NAME}/{version}")
        start = time.perf_counter()
        candidate_pred = candidate.predict(X_test)
        inference_time = time.perf_counter() - start
        candidate_acc = float(accuracy_score(y_test, candidate_pred))

        client = MlflowClient()
        champion_acc = None
        try:
            champion = load_model(f"models:/{MODEL_NAME}@champion")
            champion_acc = float(accuracy_score(y_test, champion.predict(X_test)))
        except Exception:
            logging.info("No champion yet; candidate becomes the first champion")

        time_ok = inference_time < INFERENCE_TIME_THRESHOLD
        good_enough = champion_acc is None or candidate_acc >= champion_acc
        promote = good_enough and time_ok

        client.log_metric(train_info["run_id"], "candidate_accuracy", candidate_acc)
        if champion_acc is not None:
            client.log_metric(train_info["run_id"], "champion_accuracy", champion_acc)
        client.log_metric(train_info["run_id"], "inference_time_seconds", inference_time)

        result = {
            "candidate_version": version,
            "candidate_acc": candidate_acc,
            "champion_acc": champion_acc,
            "inference_time": inference_time,
            "time_ok": time_ok,
            "promote": promote,
        }
        logging.info("Evaluation result: %s", result)
        return result

    @task
    def promote_to_champion(evaluation: dict) -> str:
        """Set the @champion alias if the candidate passed; otherwise alert ML Alerts."""
        import mlflow
        from mlflow import MlflowClient

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        version = evaluation["candidate_version"]
        if not evaluation["promote"]:
            reason = _rejection_reason(evaluation)
            # A rejected candidate must not seed the drift baseline, so drop the
            # stats save_training_stats wrote for it. Only promoted (champion)
            # versions remain in training_stats.
            PostgresHook(postgres_conn_id="app_db").run(
                "DELETE FROM training_stats WHERE model_version = %s",
                parameters=(version,),
            )
            _send_ml_alert(reason, evaluation)
            raise AirflowSkipException(f"Candidate v{version} not promoted: {reason}")
        MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", version)
        logging.info("Promoted model version %s to @champion", version)
        return version

    @task
    def notify_api_reload(promoted_version: str) -> None:
        resp = requests.post(f"{API_URL}/reload-model", timeout=30)
        resp.raise_for_status()
        logging.info("API reloaded to champion v%s: %s", promoted_version, resp.json())

    @task
    def archive_data(load_info: dict, promoted_version: str) -> None:
        """Move the consumed good_data files to archived_data (only after promotion)."""
        os.makedirs(ARCHIVED_DATA_DIR, exist_ok=True)
        moved = 0
        for file_name in load_info["new_files"]:
            src = os.path.join(GOOD_DATA_DIR, file_name)
            if os.path.exists(src):
                shutil.move(src, os.path.join(ARCHIVED_DATA_DIR, file_name))
                moved += 1
        logging.info("Archived %d file(s) to archived_data for champion v%s", moved, promoted_version)

    load_info = load_data()
    train_info = train_model(load_info)
    stats = save_training_stats(train_info)
    evaluation = evaluate_candidate(train_info)
    stats >> evaluation
    promoted = promote_to_champion(evaluation)
    notify_api_reload(promoted)
    archive_data(load_info, promoted)


training_dag()
