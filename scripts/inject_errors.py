import argparse
import random

import numpy as np
import pandas as pd

# Required feature columns the ingestion pipeline validates.
REQUIRED_COLS = ["loan_amnt", "term", "int_rate", "annual_inc", "dti"]
# Numeric columns eligible for numeric-style corruptions.
NUMERIC_COLS = ["loan_amnt", "int_rate", "annual_inc", "dti"]
# term is a categorical value set; anything outside it is a consistency error.
INVALID_TERMS = [12, 24, 48]


def _present(cols, df):
    """Subset of cols still present in df (robust to a dropped column)."""
    return [c for c in cols if c in df.columns]


def missing_value(df, idx):
    """Completeness: null a required column."""
    cols = _present(REQUIRED_COLS, df)
    if not cols:
        return "missing_value"
    df.at[idx, random.choice(cols)] = np.nan
    return "missing_value"


def wrong_type(df, idx):
    """Type: put a non-numeric string in a numeric column."""
    cols = _present(NUMERIC_COLS, df)
    if not cols:
        return "wrong_type"
    col = random.choice(cols)
    df[col] = df[col].astype(object)
    df.at[idx, col] = "unknown"
    return "wrong_type"


def out_of_range(df, idx):
    """Validity: negative value in a numeric column."""
    cols = _present(NUMERIC_COLS, df)
    if not cols:
        return "out_of_range"
    df.at[idx, random.choice(cols)] = -999
    return "out_of_range"


def outlier(df, idx):
    """Statistical outlier: an implausibly large value in a numeric column."""
    cols = _present(NUMERIC_COLS, df)
    if not cols:
        return "outlier"
    col = random.choice(cols)
    safe_max = pd.to_numeric(df[col], errors="coerce").max()
    df.at[idx, col] = safe_max * 50
    return "outlier"


def invalid_category(df, idx):
    """Consistency: a term value outside the allowed categorical set {36, 60}."""
    if "term" not in df.columns:
        return "invalid_category"
    df.at[idx, "term"] = random.choice(INVALID_TERMS)
    return "invalid_category"


def format_corruption(df, idx):
    """Format mismatch: a non-parseable string in the term column."""
    if "term" not in df.columns:
        return "format_corruption"
    df["term"] = df["term"].astype(object)
    df.at[idx, "term"] = "36months"
    return "format_corruption"


def swap_columns(df, idx):
    """Cross-field inconsistency: swap two numeric fields for a row."""
    pair = _present(["loan_amnt", "annual_inc"], df)
    if len(pair) < 2:
        pair = _present(NUMERIC_COLS, df)[:2]
    if len(pair) < 2:
        return "swap_columns"
    a, b = pair[0], pair[1]
    df.at[idx, a], df.at[idx, b] = df.at[idx, b], df.at[idx, a]
    return "swap_columns"


def missing_column(df):
    """Schema: drop a required column from the whole file."""
    col = random.choice(_present(NUMERIC_COLS, df))
    df.drop(columns=[col], inplace=True)
    return col


def duplicate_rows(df, frac=0.02, random_state=None):
    """Duplicate primary keys: append a fraction of the rows (at least one)."""
    n = max(1, round(frac * len(df)))
    dup = df.sample(n=n, random_state=random_state)
    return pd.concat([df, dup], ignore_index=True)


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)

    df = pd.read_csv(args.input)
    original_len = len(df)

    # Schema error is a file-level drop; the row injectors below stay robust to it.
    if args.p_missing_column > 0 and random.random() < args.p_missing_column:
        dropped = missing_column(df)
        print(f"Schema error: dropped column '{dropped}'")

    error_funcs = [
        missing_value,
        wrong_type,
        out_of_range,
        outlier,
        invalid_category,
        format_corruption,
        swap_columns,
    ]
    error_probs = [
        args.p_missing,
        args.p_wrong_type,
        args.p_out_of_range,
        args.p_outlier,
        args.p_consistency,
        args.p_format,
        args.p_swap,
    ]

    error_counts = {fn.__name__: 0 for fn in error_funcs}
    error_counts["duplicate_rows"] = 0

    n_corrupt = int(len(df) * args.corruption_rate)
    rows = random.sample(list(df.index), n_corrupt) if n_corrupt > 0 else []

    if any(p > 0 for p in error_probs):
        for idx in rows:
            fn = random.choices(error_funcs, weights=error_probs, k=1)[0]
            error_counts[fn(df, idx)] += 1

    if args.p_duplicate > 0:
        df = duplicate_rows(df)
        error_counts["duplicate_rows"] = len(df) - original_len

    df.to_csv(args.output, index=False)

    print(f"\nOriginal rows: {original_len} -> Final rows: {len(df)}")
    for k, v in error_counts.items():
        if v > 0:
            print(f"  {k}: {v}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inject errors into a CSV dataset")

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--corruption-rate", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--p-missing", type=float, default=0.3)
    parser.add_argument("--p-wrong-type", type=float, default=0.15)
    parser.add_argument("--p-out-of-range", type=float, default=0.15)
    parser.add_argument("--p-outlier", type=float, default=0.1)
    parser.add_argument("--p-consistency", type=float, default=0.15)
    parser.add_argument("--p-format", type=float, default=0.15)
    parser.add_argument("--p-swap", type=float, default=0.15)
    parser.add_argument("--p-duplicate", type=float, default=0.05)
    parser.add_argument("--p-missing-column", type=float, default=0.0)

    args = parser.parse_args()
    main(args)
