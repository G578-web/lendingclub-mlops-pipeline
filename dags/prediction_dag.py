import json
import logging
import os
from datetime import timedelta

import pandas as pd
import pendulum
import requests
from airflow.exceptions import AirflowSkipException
from airflow.sdk import dag, task

DATA_DIR = "/opt/airflow/data"
GOOD_DATA_DIR = os.path.join(DATA_DIR, "good_data")
STATE_FILE = os.path.join(DATA_DIR, ".prediction_state.json")
API_URL = os.getenv("API_URL", "http://api:8000")

REQUIRED_COLUMNS = ["loan_amnt", "term", "int_rate", "annual_inc", "dti"]


def load_last_run_ts() -> float:
    """Return the timestamp of the newest file predicted in a previous run."""
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f).get("last_run_ts", 0.0)
    return 0.0


def save_last_run_ts(ts: float) -> None:
    with open(STATE_FILE, "w") as f:
        json.dump({"last_run_ts": ts}, f)


@dag(
    dag_id="prediction_dag",
    description="Make scheduled predictions on new ingested data",
    tags=["dsp", "prediction"],
    schedule=timedelta(minutes=2),
    start_date=pendulum.today("UTC"),
    catchup=False,
    max_active_runs=1,
)
def prediction_dag():

    @task
    def check_for_new_data() -> list[str]:
        """List good_data files ingested since the last prediction run.

        Files are left in good_data; only the training DAG archives them after
        a successful model promotion. When there is nothing new, the run is
        skipped so no empty prediction is made.
        """
        if not os.path.isdir(GOOD_DATA_DIR):
            raise AirflowSkipException("good_data/ does not exist yet")

        last_run_ts = load_last_run_ts()
        new_files = [
            f
            for f in os.listdir(GOOD_DATA_DIR)
            if f.endswith(".csv")
            and os.path.getmtime(os.path.join(GOOD_DATA_DIR, f)) > last_run_ts
        ]
        if not new_files:
            raise AirflowSkipException("No new files in good_data/ since last run")

        new_files = sorted(new_files)
        logging.info("Found %d new file(s): %s", len(new_files), new_files)
        return new_files

    @task
    def make_predictions(new_files: list[str]) -> None:
        """Read every new file and send all rows to the API in one batch call."""
        frames = []
        latest_ts = load_last_run_ts()

        for file_name in new_files:
            file_path = os.path.join(GOOD_DATA_DIR, file_name)
            if not os.path.exists(file_path):
                logging.warning("File disappeared: %s", file_path)
                continue
            df = pd.read_csv(file_path)
            if not set(REQUIRED_COLUMNS).issubset(df.columns):
                logging.warning("%s missing required columns, skipping", file_name)
                continue
            frames.append(df[REQUIRED_COLUMNS])
            latest_ts = max(latest_ts, os.path.getmtime(file_path))

        if not frames:
            logging.info("No valid rows to predict")
            return

        combined = pd.concat(frames, ignore_index=True)
        payload = {
            "features": combined.to_dict(orient="records"),
            "source": "scheduled",
        }

        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=60)
        resp.raise_for_status()
        predicted = len(resp.json().get("predictions", []))
        logging.info("Predicted %d rows from %d file(s)", predicted, len(frames))

        # Advance the marker only after a successful call so a failed run retries.
        save_last_run_ts(latest_ts)

    files = check_for_new_data()
    make_predictions(files)


prediction_dag()
