"""
Generate batch files for raw_data/ from existing good_data/ CSVs.
Produces a mix of clean, low, medium, high, and schema-error batches.

Usage:
    python scripts/generate_demo_batches.py [--num-files N] [--output-dir DIR]
"""

import argparse
import os
import random
import sys

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Error injectors (same logic as inject_errors.py)
# ---------------------------------------------------------------------------

NUMERIC_COLS = ["loan_amnt", "int_rate", "annual_inc", "dti"]


def _inject_missing(df, idx):
    col = random.choice(list(df.columns))
    df.at[idx, col] = np.nan


def _inject_wrong_type(df, idx):
    col = random.choice(NUMERIC_COLS)
    df[col] = df[col].astype(object)
    df.at[idx, col] = "unknown"


def _inject_out_of_range(df, idx):
    col = random.choice(NUMERIC_COLS)
    df.at[idx, col] = -999


def _inject_outlier(df, idx):
    col = random.choice(NUMERIC_COLS)
    safe_max = pd.to_numeric(df[col], errors="coerce").max()
    df.at[idx, col] = safe_max * 50


def _inject_format(df, idx):
    if "term" in df.columns:
        df["term"] = df["term"].astype(object)
        df.at[idx, "term"] = "36months"


def _inject_swap(df, idx):
    if "loan_amnt" in df.columns and "annual_inc" in df.columns:
        df.at[idx, "loan_amnt"], df.at[idx, "annual_inc"] = (
            df.at[idx, "annual_inc"],
            df.at[idx, "loan_amnt"],
        )


INJECTORS = [
    _inject_missing,
    _inject_wrong_type,
    _inject_out_of_range,
    _inject_outlier,
    _inject_format,
    _inject_swap,
]


def corrupt(df: pd.DataFrame, rate: float, seed: int) -> pd.DataFrame:
    """Return a copy of df with ~rate fraction of rows corrupted."""
    df = df.copy()
    random.seed(seed)
    np.random.seed(seed)
    n = max(1, int(len(df) * rate))
    indices = random.sample(list(df.index), min(n, len(df)))
    for idx in indices:
        fn = random.choice(INJECTORS)
        fn(df, idx)
    return df


def drop_column(df: pd.DataFrame) -> pd.DataFrame:
    """Drop one required column to simulate a schema error."""
    df = df.copy()
    col = random.choice(NUMERIC_COLS)
    df.drop(columns=[col], inplace=True)
    print(f"  [schema error] dropped column '{col}'")
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate demo batch files.")
    parser.add_argument("--num-files", type=int, default=30)
    parser.add_argument("--output-dir", default="data/raw_data")
    parser.add_argument("--source-dir", default="data/good_data")
    args = parser.parse_args()

    source_dir = args.source_dir
    output_dir = args.output_dir
    num_files = args.num_files

    # Load all available source data
    source_files = [f for f in os.listdir(source_dir) if f.endswith(".csv")]
    if not source_files:
        print(f"ERROR: no CSV files found in {source_dir}", file=sys.stderr)
        sys.exit(1)

    frames = [pd.read_csv(os.path.join(source_dir, f)) for f in source_files]
    source_df = pd.concat(frames, ignore_index=True)
    print(f"Loaded {len(source_df)} rows from {len(source_files)} source file(s).")

    os.makedirs(output_dir, exist_ok=True)

    clean_count = max(1, int(num_files * 0.40))
    low_count = max(1, int(num_files * 0.25))
    medium_count = max(1, int(num_files * 0.25))
    high_count = num_files - clean_count - low_count - medium_count - 1
    schema_count = 1

    profiles = (
        [("clean",  0.00)] * clean_count +
        [("low",    0.07)] * low_count +
        [("medium", 0.30)] * medium_count +
        [("high",   0.65)] * high_count +
        [("schema", 0.00)] * schema_count
    )
    random.shuffle(profiles)

    rows_per_file = max(50, len(source_df) // num_files)

    generated = 0
    for i, (label, rate) in enumerate(profiles):
        file_num = i + 1

        # Sample rows (with replacement so we can generate many files)
        chunk = source_df.sample(
            n=rows_per_file, replace=True, random_state=i
        ).reset_index(drop=True)

        if label == "schema":
            chunk = drop_column(chunk)
        elif rate > 0:
            chunk = corrupt(chunk, rate, seed=i * 7)

        out_path = os.path.join(output_dir, f"batch_{file_num}.csv")
        chunk.to_csv(out_path, index=False)
        print(f"  batch_{file_num}.csv  [{label:6s}]  {len(chunk)} rows")
        generated += 1

    print(f"\nDone — {generated} files written to '{output_dir}'.")
    print("Profile summary:")
    print(f"  clean={clean_count}  low={low_count}  "
          f"medium={medium_count}  high={high_count}  schema=1")


if __name__ == "__main__":
    main()
