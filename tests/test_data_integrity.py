"""Data integrity and zero-label-leakage verification tests."""

from __future__ import annotations

import pandas as pd

from config.settings import AUDIT_GROUP_COLUMN, PROCESSED_DATA_DIR
from src.db import count_rows, read_table
from src.features import engineer_credit_features


def test_sql_table_volumes() -> None:
    counts = count_rows()
    assert counts["transactions"] == 20_000
    assert counts["loan_applications"] == 5_000
    assert 10 <= counts["policy_documents"] <= 20


def test_fraud_prior_count_is_strictly_causal() -> None:
    df = read_table("transactions").sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)
    expected_prior = df.groupby("customer_id").cumcount()
    assert (df["prior_count"] == expected_prior).all(), "prior_count violates strict causal ordering!"


def test_fraud_temporal_split_zero_overlap() -> None:
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "fraud_train.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "fraud_test.csv")
    assert len(train_df) + len(test_df) == 20_000
    assert train_df["timestamp"].max() <= test_df["timestamp"].min()
    assert set(train_df["transaction_id"]).isdisjoint(set(test_df["transaction_id"]))


def test_credit_applicant_split_zero_overlap() -> None:
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "credit_train.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "credit_test.csv")
    assert len(train_df) + len(test_df) == 5_000
    assert set(train_df["applicant_id"]).isdisjoint(set(test_df["applicant_id"]))


def test_synthetic_group_excluded_from_credit_features() -> None:
    loans = read_table("loan_applications").head(20)
    feats = engineer_credit_features(loans)
    assert AUDIT_GROUP_COLUMN not in feats.columns
    assert "default_label" not in feats.columns
    assert "applicant_id" not in feats.columns
