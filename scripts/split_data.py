"""
Split a dataset into multiple files of exactly 10 rows each, written to the
raw_data folder that feeds the ingestion job.

Usage:
    python scripts/split_data.py <dataset_path> <raw_data_dir> <num_files>

Example:
    python scripts/split_data.py data/inference.csv data/raw_data 30

Each generated file contains exactly 10 rows (Defense 1 requirement).
"""

import argparse
import os
import sys

import pandas as pd

ROWS_PER_FILE = 10


def split_dataset(dataset_path: str, raw_data_dir: str, num_files: int) -> int:
    df = pd.read_csv(dataset_path)

    rows_needed = num_files * ROWS_PER_FILE
    if len(df) < rows_needed:
        # Sample with replacement so we can always produce the requested
        # number of full 10-row files for the demo.
        print(
            f"Dataset has {len(df)} rows but {rows_needed} are needed; "
            f"sampling with replacement to fill {num_files} files."
        )
        df = df.sample(n=rows_needed, replace=True, random_state=42).reset_index(drop=True)
    else:
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    os.makedirs(raw_data_dir, exist_ok=True)

    for i in range(num_files):
        chunk = df.iloc[i * ROWS_PER_FILE:(i + 1) * ROWS_PER_FILE]
        out_path = os.path.join(raw_data_dir, f"batch_{i + 1}.csv")
        chunk.to_csv(out_path, index=False)

    print(f"Wrote {num_files} files of {ROWS_PER_FILE} rows each to '{raw_data_dir}'.")
    return num_files


def main():
    parser = argparse.ArgumentParser(
        description="Split a dataset into files of exactly 10 rows for ingestion."
    )
    parser.add_argument("dataset_path", help="Path to the source dataset (CSV)")
    parser.add_argument("raw_data_dir", help="Destination raw_data folder")
    parser.add_argument("num_files", type=int, help="Number of files to generate")
    args = parser.parse_args()

    if args.num_files < 1:
        print("ERROR: num_files must be >= 1", file=sys.stderr)
        sys.exit(1)
    if not os.path.exists(args.dataset_path):
        print(f"ERROR: dataset not found: {args.dataset_path}", file=sys.stderr)
        sys.exit(1)

    split_dataset(args.dataset_path, args.raw_data_dir, args.num_files)


if __name__ == "__main__":
    main()
