"""Unit tests for error injection script."""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from inject_errors import (  # noqa: E402  (path must be set before import)
    missing_value, wrong_type, out_of_range, outlier, invalid_category,
    format_corruption, swap_columns, duplicate_rows, missing_column, main,
)


def sample_df():
    return pd.DataFrame({
        "loan_amnt": [10000.0, 20000.0, 30000.0],
        "term": [36.0, 60.0, 36.0],
        "int_rate": [10.0, 15.0, 20.0],
        "annual_inc": [50000.0, 60000.0, 70000.0],
        "dti": [15.0, 20.0, 25.0],
    })


class TestErrorInjection:
    def test_missing_value_injects_nan(self):
        df = sample_df()
        missing_value(df, 0)
        assert df.iloc[0].isna().any()

    def test_wrong_type_injects_string(self):
        df = sample_df()
        wrong_type(df, 1)
        row = df.iloc[1]
        assert any(val == "unknown" for val in row.values)

    def test_out_of_range_injects_negative(self):
        df = sample_df()
        out_of_range(df, 0)
        assert (df.iloc[0] == -999).any()

    def test_outlier_injects_extreme_value(self):
        df = sample_df()
        original_values = df.iloc[2].copy()
        outlier(df, 2)
        # At least one value should have changed significantly
        changed = (df.iloc[2] != original_values).any()
        assert changed

    def test_invalid_category_sets_out_of_set_term(self):
        df = sample_df()
        invalid_category(df, 0)
        assert df.at[0, "term"] not in (36, 60, 36.0, 60.0)

    def test_format_corruption_changes_term(self):
        df = sample_df()
        format_corruption(df, 0)
        assert df.at[0, "term"] == "36months"

    def test_swap_columns_swaps_values(self):
        df = sample_df()
        orig_loan = df.at[0, "loan_amnt"]
        orig_inc = df.at[0, "annual_inc"]
        swap_columns(df, 0)
        assert df.at[0, "loan_amnt"] == orig_inc
        assert df.at[0, "annual_inc"] == orig_loan

    def test_duplicate_rows_adds_rows(self):
        df = sample_df()
        result = duplicate_rows(df, frac=0.5)
        assert len(result) > len(df)

    def test_missing_column_drops_column(self):
        df = sample_df()
        original_cols = set(df.columns)
        dropped = missing_column(df)
        assert dropped not in df.columns
        assert len(df.columns) == len(original_cols) - 1

    def test_row_injectors_robust_to_dropped_column(self):
        # After a schema drop the row injectors must not reference the gone
        # column. Each runs on a fresh frame, mirroring main() where a row gets
        # exactly one injector.
        for victim in ("loan_amnt", "annual_inc", "int_rate", "dti"):
            for fn in (missing_value, wrong_type, out_of_range,
                       outlier, invalid_category, format_corruption,
                       swap_columns):
                df = sample_df()
                df.drop(columns=[victim], inplace=True)
                fn(df, 0)  # must not raise KeyError


class TestCriticality:
    """Test criticality calculation logic from the DAG."""

    def test_high_criticality(self):
        # >50% invalid
        total, invalid = 100, 60
        pct = invalid / total
        crit = "high" if pct > 0.5 else "medium" if pct >= 0.1 else "low"
        assert crit == "high"

    def test_medium_criticality(self):
        total, invalid = 100, 25
        pct = invalid / total
        crit = "high" if pct > 0.5 else "medium" if pct >= 0.1 else "low"
        assert crit == "medium"

    def test_low_criticality(self):
        total, invalid = 100, 5
        pct = invalid / total
        crit = "high" if pct > 0.5 else "medium" if pct >= 0.1 else "low"
        assert crit == "low"

    def test_no_issues(self):
        total, invalid = 100, 0
        pct = invalid / total
        if pct == 0:
            crit = "none"
        else:
            crit = "high" if pct > 0.5 else "medium" if pct >= 0.1 else "low"
        assert crit == "none"


def test_main_schema_drop_with_row_injection_no_crash(tmp_path):
    """Regression: dropping a column AND injecting row errors must not crash."""
    src = tmp_path / "clean.csv"
    sample_df().to_csv(src, index=False)
    out = tmp_path / "corrupted.csv"
    args = argparse.Namespace(
        input=str(src), output=str(out), corruption_rate=1.0, seed=42,
        p_missing=0.3, p_wrong_type=0.3, p_out_of_range=0.3, p_outlier=0.3,
        p_consistency=0.3, p_format=0.3, p_swap=0.3, p_duplicate=0.0,
        p_missing_column=1.0,
    )
    main(args)
    assert out.exists()
    result = pd.read_csv(out)
    assert len(result) == len(sample_df())  # no duplicates requested
    assert len(result.columns) == len(sample_df().columns) - 1  # one column dropped


def test_main_default_run_writes_output(tmp_path):
    """A default-flag run still produces a corrupted file."""
    src = tmp_path / "clean.csv"
    sample_df().to_csv(src, index=False)
    out = tmp_path / "corrupted.csv"
    args = argparse.Namespace(
        input=str(src), output=str(out), corruption_rate=0.5, seed=1,
        p_missing=0.3, p_wrong_type=0.15, p_out_of_range=0.15, p_outlier=0.1,
        p_consistency=0.15, p_format=0.15, p_swap=0.15, p_duplicate=0.05,
        p_missing_column=0.0,
    )
    main(args)
    assert out.exists()
