import glob
import logging
import os
import random
from datetime import timedelta

import pandas as pd
import pendulum
from airflow.exceptions import AirflowSkipException
from airflow.providers.postgres.hooks.postgres import PostgresHook
from airflow.sdk import dag, task

DATA_DIR = "/opt/airflow/data"
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw_data")
GOOD_DATA_DIR = os.path.join(DATA_DIR, "good_data")
BAD_DATA_DIR = os.path.join(DATA_DIR, "bad_data")

GE_DATA_DOCS_DIR = "/opt/airflow/ge_data_docs"

REQUIRED_COLUMNS = ["loan_amnt", "term", "int_rate", "annual_inc", "dti"]
NUMERIC_COLUMNS = ["loan_amnt", "int_rate", "annual_inc", "dti"]

# Upper bounds for statistical-outlier detection (values above these are
# implausible for LendingClub loans and flagged as outliers). int_rate is
# already bounded by its 0-100 range check.
OUTLIER_MAX = {"loan_amnt": 1_000_000, "annual_inc": 10_000_000, "dti": 1000}

API_URL = os.getenv("API_URL", "http://api:8000")
TEAMS_WEBHOOK_URL = os.getenv("TEAMS_WEBHOOK_URL", "")
DATA_DOCS_BASE_URL = os.getenv("DATA_DOCS_BASE_URL", "http://localhost:8081")


@dag(
    dag_id="ingestion_dag",
    description="Ingest and validate data quality",
    tags=["dsp", "ingestion"],
    schedule=timedelta(minutes=1),
    start_date=pendulum.today("UTC"),
    catchup=False,
    max_active_runs=1,
)
def ingestion_dag():

    @task
    def read_data() -> dict:
        files = [f for f in os.listdir(RAW_DATA_DIR) if f.endswith(".csv")]
        if not files:
            raise AirflowSkipException("No CSV files in raw_data/")

        file_name = random.choice(files)
        file_path = os.path.join(RAW_DATA_DIR, file_name)

        df = pd.read_csv(file_path)
        os.remove(file_path)

        logging.info("Read %s (%d rows), file deleted", file_name, len(df))
        # Cast to object so nulls become real None (JSON-safe for XCom); leaving
        # NaN in a numeric column breaks XCom serialization.
        df = df.astype(object).where(df.notna(), None)
        return {
            "file_name": file_name,
            "data": df.to_dict(orient="records"),
            "columns": list(df.columns),
        }

    @task
    def validate_data(data_info: dict) -> dict:
        import great_expectations as gx

        file_name = data_info["file_name"]
        columns = data_info["columns"]
        df = pd.DataFrame(data_info["data"])
        total_rows = len(df)

        missing_cols = [c for c in REQUIRED_COLUMNS if c not in columns]
        if missing_cols:
            logging.warning("Schema error — missing columns: %s", missing_cols)
            return {
                "file_name": file_name,
                "total_rows": total_rows,
                "valid_rows": 0,
                "invalid_rows": total_rows,
                "invalid_indices": list(range(total_rows)),
                "criticality": "high",
                "schema_error": True,
                "missing_columns": missing_cols,
                "report_filename": "",
                "error_counts": {
                    "null": 0, "type_error": 0, "range": 0,
                    "consistency": 0, "duplicate": 0, "outlier": 0, "schema": 1,
                },
            }

        context = gx.get_context(mode="ephemeral")
        context.variables.config.data_docs_sites = {
            "local_site": {
                "class_name": "SiteBuilder",
                "store_backend": {
                    "class_name": "TupleFilesystemStoreBackend",
                    "base_directory": GE_DATA_DOCS_DIR,
                },
            },
        }

        data_source = context.data_sources.add_pandas("pandas_ds")
        data_asset = data_source.add_dataframe_asset(name="ingested_data")
        batch_def = data_asset.add_batch_definition_whole_dataframe("batch_def")

        suite = context.suites.add(gx.ExpectationSuite(name="ingestion_suite"))

        for col in REQUIRED_COLUMNS:
            suite.add_expectation(
                gx.expectations.ExpectColumnValuesToNotBeNull(column=col)
            )

        # Validity: values at or above the business lower bound
        suite.add_expectation(
            gx.expectations.ExpectColumnValuesToBeBetween(column="loan_amnt", min_value=0)
        )
        suite.add_expectation(
            gx.expectations.ExpectColumnValuesToBeBetween(column="int_rate", min_value=0, max_value=100)
        )
        suite.add_expectation(
            gx.expectations.ExpectColumnValuesToBeBetween(column="annual_inc", min_value=0)
        )
        suite.add_expectation(
            gx.expectations.ExpectColumnValuesToBeBetween(column="dti", min_value=0)
        )
        # Outlier: implausibly large values (upper cap only, kept separate from range)
        for col, cap in OUTLIER_MAX.items():
            suite.add_expectation(
                gx.expectations.ExpectColumnValuesToBeBetween(column=col, max_value=cap)
            )
        # Consistency: term must be an allowed categorical value
        suite.add_expectation(
            gx.expectations.ExpectColumnValuesToBeInSet(
                column="term", value_set=[36, 60, 36.0, 60.0]
            )
        )
        # Duplicate rows across all required columns
        suite.add_expectation(
            gx.expectations.ExpectCompoundColumnsToBeUnique(column_list=REQUIRED_COLUMNS)
        )

        validation_def = context.validation_definitions.add(
            gx.ValidationDefinition(
                name="ingestion_validation",
                data=batch_def,
                suite=suite,
            )
        )

        checkpoint = context.checkpoints.add(
            gx.Checkpoint(
                name="ingestion_checkpoint",
                validation_definitions=[validation_def],
                actions=[gx.checkpoint.UpdateDataDocsAction(name="update_data_docs")],
                result_format="COMPLETE",
            )
        )

        # Coerce numeric columns so the range/outlier checks operate on numbers;
        # non-numeric strings become NaN and are attributed to type errors below.
        df_gx = df.copy()
        for col in NUMERIC_COLUMNS:
            df_gx[col] = pd.to_numeric(df_gx[col], errors="coerce")

        checkpoint_result = checkpoint.run(batch_parameters={"dataframe": df_gx})

        report_filename = ""
        html_files = glob.glob(
            os.path.join(GE_DATA_DOCS_DIR, "validations", "**", "*.html"),
            recursive=True,
        )
        if html_files:
            newest = max(html_files, key=os.path.getmtime)
            report_filename = os.path.relpath(newest, GE_DATA_DOCS_DIR)

        # Read invalid rows and per-category counts straight from the GX results.
        error_counts = {
            "null": 0, "type_error": 0, "range": 0,
            "consistency": 0, "duplicate": 0, "outlier": 0, "schema": 0,
        }
        invalid_indices = set()
        gx_null_cells = 0

        for validation_result in checkpoint_result.run_results.values():
            for result in validation_result.results:
                config = result.expectation_config
                summary = result.result or {}
                count = summary.get("unexpected_count") or 0
                invalid_indices.update(
                    int(i) for i in (summary.get("unexpected_index_list") or [])
                )
                if config.type == "expect_column_values_to_not_be_null":
                    gx_null_cells += count
                elif config.type == "expect_column_values_to_be_in_set":
                    error_counts["consistency"] += count
                elif config.type == "expect_compound_columns_to_be_unique":
                    error_counts["duplicate"] += count
                elif config.type == "expect_column_values_to_be_between":
                    if config.kwargs.get("min_value") is None:
                        error_counts["outlier"] += count
                    else:
                        error_counts["range"] += count

        # GX counts coerced non-numeric values as nulls; reclassify those as type
        # errors so completeness and type stay distinct categories.
        type_cells = 0
        for col in NUMERIC_COLUMNS:
            coerced = pd.to_numeric(df[col], errors="coerce")
            type_cells += int((coerced.isna() & df[col].notna()).sum())
        error_counts["type_error"] = type_cells
        error_counts["null"] = max(0, gx_null_cells - type_cells)

        invalid_mask = pd.Series(df.index.isin(invalid_indices), index=df.index)

        invalid_count = int(invalid_mask.sum())
        valid_count = total_rows - invalid_count
        invalid_pct = invalid_count / total_rows if total_rows > 0 else 0

        if invalid_pct > 0.5:
            criticality = "high"
        elif invalid_pct >= 0.1:
            criticality = "medium"
        elif invalid_pct > 0:
            criticality = "low"
        else:
            criticality = "none"

        logging.info(
            "Validation: %d/%d invalid (%.1f%%) — %s",
            invalid_count, total_rows, invalid_pct * 100, criticality,
        )

        return {
            "file_name": file_name,
            "total_rows": total_rows,
            "valid_rows": valid_count,
            "invalid_rows": invalid_count,
            "invalid_indices": invalid_mask[invalid_mask].index.tolist(),
            "criticality": criticality,
            "schema_error": False,
            "missing_columns": [],
            "report_filename": report_filename,
            "error_counts": error_counts,
        }

    @task
    def save_statistics(validation_results: dict) -> None:
        hook = PostgresHook(postgres_conn_id="app_db")

        hook.run("""
            CREATE TABLE IF NOT EXISTS ingestion_stats (
                id SERIAL PRIMARY KEY,
                file_name VARCHAR(255) NOT NULL,
                ingested_at TIMESTAMP DEFAULT NOW(),
                total_rows INTEGER NOT NULL,
                valid_rows INTEGER NOT NULL,
                invalid_rows INTEGER NOT NULL,
                criticality VARCHAR(10) NOT NULL,
                null_count INTEGER DEFAULT 0,
                type_error_count INTEGER DEFAULT 0,
                range_error_count INTEGER DEFAULT 0,
                consistency_count INTEGER DEFAULT 0,
                duplicate_count INTEGER DEFAULT 0,
                outlier_count INTEGER DEFAULT 0,
                schema_error BOOLEAN DEFAULT FALSE
            )
        """)
        # Keep older databases in sync with the schema above
        for column in ("consistency_count", "outlier_count"):
            hook.run(
                f"ALTER TABLE ingestion_stats "
                f"ADD COLUMN IF NOT EXISTS {column} INTEGER DEFAULT 0"
            )

        errors = validation_results["error_counts"]
        hook.run(
            """
            INSERT INTO ingestion_stats
                (file_name, total_rows, valid_rows, invalid_rows,
                 criticality, null_count, type_error_count,
                 range_error_count, consistency_count,
                 duplicate_count, outlier_count, schema_error)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """,
            parameters=(
                validation_results["file_name"],
                validation_results["total_rows"],
                validation_results["valid_rows"],
                validation_results["invalid_rows"],
                validation_results["criticality"],
                errors.get("null", 0),
                errors.get("type_error", 0),
                errors.get("range", 0),
                errors.get("consistency", 0),
                errors.get("duplicate", 0),
                errors.get("outlier", 0),
                validation_results["schema_error"],
            ),
        )
        logging.info("Saved stats for %s", validation_results["file_name"])

    @task
    def send_alerts(validation_results: dict) -> None:
        import requests

        criticality = validation_results["criticality"]
        if criticality not in ("medium", "high"):
            logging.info("Criticality '%s' — no alert needed", criticality)
            return

        file_name = validation_results["file_name"]
        total = validation_results["total_rows"]
        invalid = validation_results["invalid_rows"]
        errors = validation_results["error_counts"]
        report_filename = validation_results.get("report_filename", "")
        pct = invalid / total * 100 if total > 0 else 0

        logging.warning(
            "ALERT [%s]: %s — %d/%d invalid (%.1f%%) | report=%s",
            criticality.upper(), file_name, invalid, total, pct,
            report_filename or "n/a",
        )

        webhook_url = TEAMS_WEBHOOK_URL
        if not webhook_url:
            return

        payload = {
            "@type": "MessageCard",
            "summary": f"Data Quality Alert - {criticality.upper()}",
            "themeColor": "FF0000" if criticality == "high" else "FFA500",
            "sections": [{
                "activityTitle": f"Data Quality Alert — {criticality.upper()}",
                "facts": [
                    {"name": "File", "value": file_name},
                    {"name": "Invalid Rows", "value": f"{invalid}/{total} ({pct:.1f}%)"},
                    {"name": "Null Errors", "value": str(errors.get("null", 0))},
                    {"name": "Type Errors", "value": str(errors.get("type_error", 0))},
                    {"name": "Range Errors", "value": str(errors.get("range", 0))},
                    {"name": "Consistency Errors", "value": str(errors.get("consistency", 0))},
                    {"name": "Outlier Errors", "value": str(errors.get("outlier", 0))},
                    {"name": "Duplicate Rows", "value": str(errors.get("duplicate", 0))},
                    {"name": "Report",
                     "value": (DATA_DOCS_BASE_URL + "/" + report_filename) if report_filename else "not available"},
                ],
            }],
        }
        try:
            resp = requests.post(webhook_url, json=payload, timeout=10)
            logging.info("Teams alert sent (status %s)", resp.status_code)
        except Exception as e:
            logging.error("Failed to send Teams alert: %s", e)

    @task
    def split_and_save_data(data_info: dict, validation_results: dict) -> None:
        df = pd.DataFrame(data_info["data"])
        file_name = data_info["file_name"]
        invalid_indices = validation_results["invalid_indices"]
        total = len(df)

        os.makedirs(GOOD_DATA_DIR, exist_ok=True)
        os.makedirs(BAD_DATA_DIR, exist_ok=True)

        if not invalid_indices:
            path = os.path.join(GOOD_DATA_DIR, file_name)
            df.to_csv(path, index=False)
            logging.info("All %d rows valid → %s", total, path)

        elif len(invalid_indices) == total:
            path = os.path.join(BAD_DATA_DIR, file_name)
            df.to_csv(path, index=False)
            logging.info("All %d rows invalid → %s", total, path)

        else:
            bad_df = df.iloc[invalid_indices]
            good_df = df.drop(index=invalid_indices)
            good_df.to_csv(os.path.join(GOOD_DATA_DIR, file_name), index=False)
            bad_df.to_csv(os.path.join(BAD_DATA_DIR, file_name), index=False)
            logging.info(
                "Split: %d good, %d bad → %s",
                len(good_df), len(bad_df), file_name,
            )

    data = read_data()
    results = validate_data(data)
    save_statistics(results)
    send_alerts(results)
    split_and_save_data(data, results)


ingestion_dag()
