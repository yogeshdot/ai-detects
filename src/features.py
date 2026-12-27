"""Leakage-free feature engineering and dataset splitting utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config.settings import (
    AUDIT_GROUP_COLUMN,
    CREDIT_TEST_RATIO,
    FRAUD_CHANNELS,
    FRAUD_MERCHANT_CATEGORIES,
    FRAUD_TEST_RATIO,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    ensure_directories,
)

# Strictly defined feature lists (never include labels, IDs, or synthetic_group)
FRAUD_NUMERIC_FEATURES = [
    "amount",
    "log_amount",
    "location_change",
    "prior_count",
    "hour_sin",
    "hour_cos",
    "is_night_tx",
    "is_new_customer",
]
FRAUD_CATEGORICAL_FEATURES = ["channel", "merchant_category"]

CREDIT_NUMERIC_FEATURES = [
    "income",
    "debt",
    "loan_amount",
    "tenure",
    "repayment_history",
    "dti_ratio",
    "lti_ratio",
    "annual_installment_to_income",
    "disposable_income_proxy",
]


def engineer_fraud_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive safe, single-row/causal numerical features for fraud detection."""
    out = pd.DataFrame(index=df.index)
    amt = np.clip(df["amount"].astype(float).to_numpy(), 0.0, None)
    ts = pd.to_datetime(df["timestamp"], utc=True)
    hour = ts.dt.hour.astype(float).to_numpy()

    out["amount"] = amt
    out["log_amount"] = np.log1p(amt)
    out["location_change"] = df["location_change"].astype(int).to_numpy()
    out["prior_count"] = df["prior_count"].astype(int).to_numpy()
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["is_night_tx"] = ((hour >= 0) & (hour <= 5)).astype(int)
    out["is_new_customer"] = (out["prior_count"] <= 2).astype(int)
    out["channel"] = df["channel"].astype(str).to_numpy()
    out["merchant_category"] = df["merchant_category"].astype(str).to_numpy()
    return out


def engineer_credit_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive safe underwriting features (explicitly EXCLUDES synthetic_group)."""
    if AUDIT_GROUP_COLUMN in df.columns:
        df = df.drop(columns=[AUDIT_GROUP_COLUMN])

    out = pd.DataFrame(index=df.index)
    income = np.clip(df["income"].astype(float).to_numpy(), 1.0, None)
    debt = np.clip(df["debt"].astype(float).to_numpy(), 0.0, None)
    loan_amount = np.clip(df["loan_amount"].astype(float).to_numpy(), 0.0, None)
    tenure = np.clip(df["tenure"].astype(float).to_numpy(), 1.0, None)
    repay = np.clip(df["repayment_history"].astype(float).to_numpy(), 0.0, 1.0)

    out["income"] = income
    out["debt"] = debt
    out["loan_amount"] = loan_amount
    out["tenure"] = tenure
    out["repayment_history"] = repay
    out["dti_ratio"] = debt / income
    out["lti_ratio"] = loan_amount / income
    out["annual_installment_to_income"] = (loan_amount / (tenure / 12.0)) / income
    out["disposable_income_proxy"] = np.maximum(income - debt, 0.0) / 100_000.0
    return out


def build_fraud_preprocessor() -> ColumnTransformer:
    """Create unfitted sklearn ColumnTransformer for fraud features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), FRAUD_NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(
                    categories=[FRAUD_CHANNELS, FRAUD_MERCHANT_CATEGORIES],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                FRAUD_CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def build_credit_preprocessor() -> ColumnTransformer:
    """Create unfitted sklearn ColumnTransformer for credit features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), CREDIT_NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def split_fraud_by_time(
    df: pd.DataFrame,
    test_ratio: float = FRAUD_TEST_RATIO,
    save: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological train/test split — strictly earliest (1-r) train, latest r test."""
    ordered = df.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)
    split_idx = int(len(ordered) * (1.0 - test_ratio))
    train_df = ordered.iloc[:split_idx].copy().reset_index(drop=True)
    test_df = ordered.iloc[split_idx:].copy().reset_index(drop=True)

    # Guardrail assertion: zero temporal overlap
    assert train_df["timestamp"].max() <= test_df["timestamp"].min(), (
        "Temporal leakage detected between fraud train and test splits!"
    )

    if save:
        ensure_directories()
        train_df.to_csv(PROCESSED_DATA_DIR / "fraud_train.csv", index=False)
        test_df.to_csv(PROCESSED_DATA_DIR / "fraud_test.csv", index=False)
    return train_df, test_df


def split_credit_by_applicant(
    df: pd.DataFrame,
    test_ratio: float = CREDIT_TEST_RATIO,
    seed: int = RANDOM_SEED,
    save: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified applicant-level split — guarantees zero applicant overlap."""
    applicant_labels = df.groupby("applicant_id")["default_label"].max().reset_index()
    train_ids, test_ids = train_test_split(
        applicant_labels["applicant_id"].to_numpy(),
        test_size=test_ratio,
        random_state=seed,
        stratify=applicant_labels["default_label"].to_numpy(),
    )
    train_set = set(train_ids)
    test_set = set(test_ids)
    assert train_set.isdisjoint(test_set), "Applicant leakage detected between credit splits!"

    train_df = df[df["applicant_id"].isin(train_set)].copy().reset_index(drop=True)
    test_df = df[df["applicant_id"].isin(test_set)].copy().reset_index(drop=True)

    if save:
        ensure_directories()
        train_df.to_csv(PROCESSED_DATA_DIR / "credit_train.csv", index=False)
        test_df.to_csv(PROCESSED_DATA_DIR / "credit_test.csv", index=False)
    return train_df, test_df
