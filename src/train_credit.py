"""Credit risk model training, calibration evaluation, and underwriting recommendations.

Models compared on strictly held-out stratified applicant test data:
1. Logistic Regression (baseline)
2. XGBoost Classifier

GOVERNANCE: `synthetic_group` is strictly EXCLUDED from model training features
and carried separately into `src/fairness.py` for post-hoc fairness auditing.
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from config.settings import (
    AUDIT_GROUP_COLUMN,
    CREDIT_DEFAULT_THRESHOLD,
    CREDIT_HIGH_RISK_THRESHOLD,
    MODELS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    ensure_directories,
)
from src.db import read_table
from src.features import (
    CREDIT_NUMERIC_FEATURES,
    build_credit_preprocessor,
    engineer_credit_features,
    split_credit_by_applicant,
)
from src.tracking import ExperimentTracker


def map_credit_recommendation(default_probability: float) -> str:
    """Map default probability to an advisory-only underwriting review action."""
    if default_probability >= CREDIT_HIGH_RISK_THRESHOLD:
        return "SENIOR_UNDERWRITER_REVIEW"
    if default_probability >= CREDIT_DEFAULT_THRESHOLD:
        return "ENHANCED_MANUAL_REVIEW"
    return "STANDARD_REVIEW_APPROVE_ELIGIBLE"


def generate_credit_reason_factors(row: dict[str, Any]) -> list[str]:
    """Explainable underwriting drivers for human analyst review."""
    factors: list[str] = []
    income = max(1.0, float(row.get("income", 1.0)))
    debt = float(row.get("debt", 0.0))
    loan_amount = float(row.get("loan_amount", 0.0))
    tenure = max(1.0, float(row.get("tenure", 36.0)))
    repay = float(row.get("repayment_history", 0.8))

    dti = debt / income
    lti = loan_amount / income
    inst_ratio = (loan_amount / (tenure / 12.0)) / income

    if dti > 0.43:
        factors.append(f"Elevated debt-to-income ratio ({dti:.1%}, policy guideline <= 43%)")
    if repay < 0.60:
        factors.append(f"Lower historical repayment score ({repay:.2f})")
    if lti > 0.75:
        factors.append(f"High loan-to-income exposure ({lti:.2f}x annual income)")
    if inst_ratio > 0.35:
        factors.append(f"High annual installment burden ({inst_ratio:.1%} of income)")
    if income < 24_000:
        factors.append(f"Income below standard streamlined threshold (${income:,.0f})")

    if not factors:
        factors.append(f"Strong baseline profile (DTI {dti:.1%}, repayment history {repay:.2f})")
    return factors[:4]


def _evaluate_credit(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")
    calibration_bins = [
        {
            "bin_index": i + 1,
            "mean_predicted_prob": round(float(pp), 4),
            "observed_default_rate": round(float(pt), 4),
            "calibration_gap": round(float(pt - pp), 4),
        }
        for i, (pt, pp) in enumerate(zip(prob_true, prob_pred))
    ]
    return {
        "threshold": float(threshold),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "calibration_bins": calibration_bins,
    }


def train_credit_models() -> dict[str, Any]:
    """Train, evaluate, log, and persist credit default models (zero group leakage)."""
    ensure_directories()
    loans_df = read_table("loan_applications")

    # Strictly applicant-level stratified split
    train_df, test_df = split_credit_by_applicant(loans_df, save=True)
    y_train = train_df["default_label"].to_numpy(dtype=int)
    y_test = test_df["default_label"].to_numpy(dtype=int)

    # Explicitly strip audit-only synthetic_group before feature engineering
    X_train_raw = engineer_credit_features(train_df.drop(columns=[AUDIT_GROUP_COLUMN], errors="ignore"))
    X_test_raw = engineer_credit_features(test_df.drop(columns=[AUDIT_GROUP_COLUMN], errors="ignore"))

    assert AUDIT_GROUP_COLUMN not in X_train_raw.columns, "Governance violation: synthetic_group in train features!"
    assert AUDIT_GROUP_COLUMN not in X_test_raw.columns, "Governance violation: synthetic_group in test features!"

    preprocessor = build_credit_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    prep_path = MODELS_DIR / "credit_preprocessor.joblib"
    joblib.dump(preprocessor, prep_path)

    results: dict[str, Any] = {}
    scored_probs: dict[str, np.ndarray] = {}

    # 1. Logistic Regression baseline (unweighted to preserve probability calibration)
    with ExperimentTracker("credit_risk", "credit_logistic_regression", {"model_type": "baseline"}) as tr:
        lr_params = {"C": 1.0, "max_iter": 1000, "random_state": RANDOM_SEED}
        lr = LogisticRegression(**lr_params)
        lr.fit(X_train, y_train)
        prob_lr = lr.predict_proba(X_test)[:, 1]
        metrics_lr = _evaluate_credit(y_test, prob_lr, threshold=CREDIT_DEFAULT_THRESHOLD)

        model_path = MODELS_DIR / "credit_logreg.joblib"
        joblib.dump(lr, model_path)
        tr.log_params({**lr_params, "features_excluded": AUDIT_GROUP_COLUMN})
        tr.log_metrics({k: v for k, v in metrics_lr.items() if isinstance(v, (int, float))})
        tr.log_artifact(model_path)

        results["logistic_regression"] = {
            "display_name": "Logistic Regression (Baseline)",
            "model_path": str(model_path.relative_to(MODELS_DIR.parent.parent)),
            "metrics": metrics_lr,
        }
        scored_probs["logistic_regression"] = prob_lr

    # 2. XGBoost Classifier (well-regularized for probability calibration)
    with ExperimentTracker("credit_risk", "credit_xgboost", {"model_type": "gradient_boosting"}) as tr:
        xgb_params = {
            "n_estimators": 220,
            "max_depth": 3,
            "learning_rate": 0.04,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_lambda": 2.0,
            "eval_metric": "logloss",
            "random_state": RANDOM_SEED,
            "n_jobs": 4,
        }
        xgb = XGBClassifier(**xgb_params)
        xgb.fit(X_train, y_train)
        prob_xgb = xgb.predict_proba(X_test)[:, 1]
        metrics_xgb = _evaluate_credit(y_test, prob_xgb, threshold=CREDIT_DEFAULT_THRESHOLD)

        model_path = MODELS_DIR / "credit_xgboost.joblib"
        joblib.dump(xgb, model_path)
        tr.log_params({**xgb_params, "features_excluded": AUDIT_GROUP_COLUMN})
        tr.log_metrics({k: v for k, v in metrics_xgb.items() if isinstance(v, (int, float))})
        tr.log_artifact(model_path)

        results["xgboost"] = {
            "display_name": "XGBoost Classifier",
            "model_path": str(model_path.relative_to(MODELS_DIR.parent.parent)),
            "metrics": metrics_xgb,
        }
        scored_probs["xgboost"] = prob_xgb

    # Champion prioritizes ROC-AUC, tie-broken by lower Brier score
    champion_key = max(
        results.keys(),
        key=lambda k: (results[k]["metrics"]["roc_auc"], -results[k]["metrics"]["brier_score"]),
    )

    # Export test predictions WITH audit-only synthetic_group solely for post-hoc fairness audit
    pred_export = test_df[
        ["applicant_id", "income", "debt", "loan_amount", "tenure", "repayment_history", "default_label", AUDIT_GROUP_COLUMN]
    ].copy()
    pred_export["default_probability"] = np.round(scored_probs[champion_key], 5)
    pred_export["predicted_default"] = (pred_export["default_probability"] >= CREDIT_DEFAULT_THRESHOLD).astype(int)
    pred_export["review_recommendation"] = [map_credit_recommendation(p) for p in pred_export["default_probability"]]
    pred_export["champion_model"] = champion_key
    pred_export.to_csv(REPORTS_DIR / "credit_test_predictions.csv", index=False)

    summary = {
        "task": "credit_risk",
        "split_strategy": "stratified_applicant_80_20",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_default_rate": round(float(y_train.mean()), 4),
        "test_default_rate": round(float(y_test.mean()), 4),
        "features_used": CREDIT_NUMERIC_FEATURES,
        "audit_only_excluded_columns": [AUDIT_GROUP_COLUMN],
        "selected_threshold": CREDIT_DEFAULT_THRESHOLD,
        "high_risk_threshold": CREDIT_HIGH_RISK_THRESHOLD,
        "champion_model": champion_key,
        "models": results,
    }
    (REPORTS_DIR / "credit_evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[train_credit] Champion={champion_key} | ROC-AUC={results[champion_key]['metrics']['roc_auc']} "
        f"| Brier={results[champion_key]['metrics']['brier_score']}"
    )
    return summary


if __name__ == "__main__":
    train_credit_models()
