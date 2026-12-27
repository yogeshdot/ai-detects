"""Fraud detection training, comparison, artifact saving, and explainability.

Models compared on strictly held-out chronological test data:
1. Logistic Regression (baseline)
2. XGBoost Classifier
3. Neural Network (TensorFlow/Keras if installed; sklearn MLPClassifier fallback)

Zero label leakage: preprocessor fits ONLY on the chronological training split.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from config.settings import (
    FRAUD_HIGH_THRESHOLD,
    FRAUD_LOW_THRESHOLD,
    MODELS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    ensure_directories,
)
from src.db import read_table
from src.features import (
    build_fraud_preprocessor,
    engineer_fraud_features,
    split_fraud_by_time,
)
from src.tracking import ExperimentTracker


def map_fraud_alert_band(risk_score: float) -> str:
    """Map risk score [0, 1] into advisory-only human-review alert band."""
    if risk_score >= FRAUD_HIGH_THRESHOLD:
        return "HIGH"
    if risk_score >= FRAUD_LOW_THRESHOLD:
        return "MEDIUM"
    return "LOW"


def generate_fraud_reason_indicators(row: dict[str, Any], risk_score: float) -> list[str]:
    """Produce concise, human-readable reason indicators for analyst triage."""
    reasons: list[str] = []
    amount = float(row.get("amount", 0.0))
    channel = str(row.get("channel", "")).lower()
    merchant = str(row.get("merchant_category", "")).lower()
    location_change = int(row.get("location_change", 0))
    prior_count = int(row.get("prior_count", 0))

    ts = pd.to_datetime(row.get("timestamp"), utc=True, errors="coerce")
    hour = int(ts.hour) if pd.notna(ts) else 12

    if channel == "wire" and location_change == 1:
        reasons.append("High-risk wire transfer combined with sudden location change")
    elif location_change == 1:
        reasons.append("Unusual location change relative to customer baseline")

    if merchant == "crypto" and amount >= 1_000:
        reasons.append(f"Elevated crypto merchant transfer (${amount:,.2f})")
    elif amount >= 2_000:
        reasons.append(f"High transaction value (${amount:,.2f})")
    elif amount >= 750:
        reasons.append(f"Above-typical transaction amount (${amount:,.2f})")

    if channel in {"wire", "online"}:
        reasons.append(f"Card-not-present / higher-risk channel ({channel})")

    if merchant in {"crypto", "electronics", "gaming"}:
        reasons.append(f"Elevated-risk merchant category ({merchant})")

    if 0 <= hour <= 5:
        reasons.append(f"Off-hours UTC timestamp ({hour:02d}:00 UTC)")

    if prior_count <= 2:
        reasons.append(f"Thin historical baseline (prior_count={prior_count})")

    if not reasons:
        if risk_score >= FRAUD_HIGH_THRESHOLD:
            reasons.append("Composite multivariate risk score exceeds HIGH triage threshold")
        elif risk_score >= FRAUD_LOW_THRESHOLD:
            reasons.append("Moderate combined behavioral signal warrants analyst review")
        else:
            reasons.append("Consistent with normal historical transaction profile")
    return reasons[:4]


def _evaluate_binary(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def _select_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.15, 0.85, 71):
        score = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return round(best_t, 3)


def _train_neural_network(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    tracker: ExperimentTracker,
) -> tuple[str, Any, np.ndarray, dict[str, Any]]:
    """Train TensorFlow/Keras NN when available, otherwise sklearn MLPClassifier."""
    pos_weight = float(max(1.0, (len(y_train) - y_train.sum()) / max(1, y_train.sum())))

    # Try TensorFlow / Keras first
    try:
        import tensorflow as tf  # type: ignore

        tf.random.set_seed(RANDOM_SEED)
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(X_train.shape[1],)),
                tf.keras.layers.Dense(64, activation="relu"),
                tf.keras.layers.Dropout(0.25),
                tf.keras.layers.Dense(32, activation="relu"),
                tf.keras.layers.Dropout(0.15),
                tf.keras.layers.Dense(1, activation="sigmoid"),
            ]
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="binary_crossentropy",
            metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")],
        )
        history = model.fit(
            X_train,
            y_train,
            epochs=20,
            batch_size=256,
            validation_split=0.15,
            class_weight={0: 1.0, 1: min(pos_weight, 10.0)},
            verbose=0,
        )
        for epoch_idx, loss_val in enumerate(history.history.get("loss", []), start=1):
            tracker.log_metrics(
                {
                    "train_loss": float(loss_val),
                    "val_loss": float(history.history["val_loss"][epoch_idx - 1]),
                },
                step=epoch_idx,
            )
        y_prob = model.predict(X_test, verbose=0).ravel().astype(float)
        params = {
            "backend": "tensorflow_keras",
            "layers": "64-32-1",
            "dropout": "0.25,0.15",
            "epochs": 20,
            "batch_size": 256,
        }
        return "fraud_nn_keras", model, y_prob, params
    except Exception:
        # Clean, deterministic fallback using sklearn MLPClassifier
        nn = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=1e-3,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=45,
            early_stopping=True,
            n_iter_no_change=8,
            random_state=RANDOM_SEED,
        )
        nn.fit(X_train, y_train)
        for epoch_idx, loss_val in enumerate(nn.loss_curve_, start=1):
            tracker.log_metrics({"train_loss": float(loss_val)}, step=epoch_idx)
        y_prob = nn.predict_proba(X_test)[:, 1].astype(float)
        params = {
            "backend": "sklearn_mlp_classifier_fallback",
            "note": "TensorFlow not installed in local runtime; architecture mirrors 64-32 ReLU MLP",
            "hidden_layer_sizes": "64,32",
            "alpha": 1e-3,
            "epochs_run": int(nn.n_iter_),
        }
        return "fraud_nn_mlp", nn, y_prob, params


def train_fraud_models() -> dict[str, Any]:
    """Train, compare, log, and persist fraud detection models."""
    ensure_directories()
    tx_df = read_table("transactions")

    # Strictly chronological split (zero temporal leakage)
    train_full_df, test_df = split_fraud_by_time(tx_df, save=True)
    # Carve chronological validation tail (15% of train) strictly for threshold tuning
    # so the held-out test set remains completely untouched until final evaluation!
    val_split_idx = int(len(train_full_df) * 0.85)
    train_sub_df = train_full_df.iloc[:val_split_idx].copy()
    val_df = train_full_df.iloc[val_split_idx:].copy()

    y_train_full = train_full_df["fraud_label"].to_numpy(dtype=int)
    y_train_sub = train_sub_df["fraud_label"].to_numpy(dtype=int)
    y_val = val_df["fraud_label"].to_numpy(dtype=int)
    y_test = test_df["fraud_label"].to_numpy(dtype=int)

    preprocessor = build_fraud_preprocessor()
    X_train_full = preprocessor.fit_transform(engineer_fraud_features(train_full_df))
    X_test = preprocessor.transform(engineer_fraud_features(test_df))

    # Validation preprocessor fit ONLY on train_sub for leakage-free threshold choice
    val_prep = build_fraud_preprocessor()
    X_train_sub = val_prep.fit_transform(engineer_fraud_features(train_sub_df))
    X_val = val_prep.transform(engineer_fraud_features(val_df))

    # Save preprocessor immediately
    prep_path = MODELS_DIR / "fraud_preprocessor.joblib"
    joblib.dump(preprocessor, prep_path)

    pos_scale = float((len(y_train_full) - y_train_full.sum()) / max(1, y_train_full.sum()))
    results: dict[str, Any] = {}
    scored_probs: dict[str, np.ndarray] = {}

    # 1. Logistic Regression baseline
    with ExperimentTracker("fraud_detection", "fraud_logistic_regression", {"model_type": "baseline"}) as tr:
        lr_params = {"C": 1.0, "class_weight": "balanced", "max_iter": 1000, "random_state": RANDOM_SEED}
        lr_val = LogisticRegression(**lr_params)
        lr_val.fit(X_train_sub, y_train_sub)
        best_t = _select_best_f1_threshold(y_val, lr_val.predict_proba(X_val)[:, 1])

        lr = LogisticRegression(**lr_params)
        lr.fit(X_train_full, y_train_full)
        prob_lr = lr.predict_proba(X_test)[:, 1]
        metrics_lr = _evaluate_binary(y_test, prob_lr, threshold=best_t)
        metrics_at_alert = _evaluate_binary(y_test, prob_lr, threshold=FRAUD_LOW_THRESHOLD)

        model_path = MODELS_DIR / "fraud_logreg.joblib"
        joblib.dump(lr, model_path)
        tr.log_params({**lr_params, "threshold_tuned_on": "chronological_val_slice"})
        tr.log_metrics({k: v for k, v in metrics_lr.items() if isinstance(v, (int, float))})
        tr.log_artifact(model_path)

        results["logistic_regression"] = {
            "display_name": "Logistic Regression (Baseline)",
            "model_path": str(model_path.relative_to(MODELS_DIR.parent.parent)),
            "metrics": metrics_lr,
            "metrics_at_alert_threshold": metrics_at_alert,
        }
        scored_probs["logistic_regression"] = prob_lr

    # 2. XGBoost Classifier
    with ExperimentTracker("fraud_detection", "fraud_xgboost", {"model_type": "gradient_boosting"}) as tr:
        xgb_params = {
            "n_estimators": 260,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "scale_pos_weight": round(min(pos_scale, 12.0), 3),
            "eval_metric": "aucpr",
            "random_state": RANDOM_SEED,
            "n_jobs": 4,
        }
        xgb_val = XGBClassifier(**xgb_params)
        xgb_val.fit(X_train_sub, y_train_sub)
        best_t = _select_best_f1_threshold(y_val, xgb_val.predict_proba(X_val)[:, 1])

        xgb = XGBClassifier(**xgb_params)
        xgb.fit(X_train_full, y_train_full)
        prob_xgb = xgb.predict_proba(X_test)[:, 1]
        metrics_xgb = _evaluate_binary(y_test, prob_xgb, threshold=best_t)
        metrics_at_alert = _evaluate_binary(y_test, prob_xgb, threshold=FRAUD_LOW_THRESHOLD)

        model_path = MODELS_DIR / "fraud_xgboost.joblib"
        joblib.dump(xgb, model_path)
        tr.log_params({**xgb_params, "threshold_tuned_on": "chronological_val_slice"})
        tr.log_metrics({k: v for k, v in metrics_xgb.items() if isinstance(v, (int, float))})
        tr.log_artifact(model_path)

        results["xgboost"] = {
            "display_name": "XGBoost Classifier",
            "model_path": str(model_path.relative_to(MODELS_DIR.parent.parent)),
            "metrics": metrics_xgb,
            "metrics_at_alert_threshold": metrics_at_alert,
        }
        scored_probs["xgboost"] = prob_xgb

    # 3. Neural Network (Keras if available, else MLPClassifier)
    with ExperimentTracker("fraud_detection", "fraud_neural_network", {"model_type": "neural_network"}) as tr:
        _, _, val_prob_nn, _ = _train_neural_network(X_train_sub, y_train_sub, X_val, y_val, tr)
        best_t = _select_best_f1_threshold(y_val, val_prob_nn)

        nn_name, nn_model, prob_nn, nn_params = _train_neural_network(X_train_full, y_train_full, X_test, y_test, tr)
        metrics_nn = _evaluate_binary(y_test, prob_nn, threshold=best_t)
        metrics_at_alert = _evaluate_binary(y_test, prob_nn, threshold=FRAUD_LOW_THRESHOLD)

        if nn_params["backend"] == "tensorflow_keras":
            model_path = MODELS_DIR / "fraud_nn.keras"
            nn_model.save(model_path)
        else:
            model_path = MODELS_DIR / "fraud_nn.joblib"
            joblib.dump(nn_model, model_path)

        tr.log_params({**nn_params, "threshold_tuned_on": "chronological_val_slice"})
        tr.log_metrics({k: v for k, v in metrics_nn.items() if isinstance(v, (int, float))})
        tr.log_artifact(model_path)

        results["neural_network"] = {
            "display_name": f"Neural Network ({nn_params['backend']})",
            "model_name": nn_name,
            "backend": nn_params["backend"],
            "model_path": str(model_path.relative_to(MODELS_DIR.parent.parent)),
            "metrics": metrics_nn,
            "metrics_at_alert_threshold": metrics_at_alert,
        }
        scored_probs["neural_network"] = prob_nn

    # Select champion by PR-AUC (appropriate for imbalanced fraud detection)
    champion_key = max(results.keys(), key=lambda k: results[k]["metrics"]["pr_auc"])

    # Persist test predictions for Tableau dashboards and audit plots
    pred_export = test_df[["transaction_id", "customer_id", "timestamp", "amount", "channel", "merchant_category", "location_change", "prior_count", "fraud_label"]].copy()
    pred_export["risk_score"] = np.round(scored_probs[champion_key], 5)
    pred_export["alert_band"] = [map_fraud_alert_band(s) for s in pred_export["risk_score"]]
    pred_export["champion_model"] = champion_key
    pred_export.to_csv(REPORTS_DIR / "fraud_test_predictions.csv", index=False)

    summary = {
        "task": "fraud_detection",
        "split_strategy": "chronological_80_20_with_val_threshold_tuning",
        "train_rows": int(len(train_full_df)),
        "test_rows": int(len(test_df)),
        "train_time_range": [str(train_full_df["timestamp"].min()), str(train_full_df["timestamp"].max())],
        "test_time_range": [str(test_df["timestamp"].min()), str(test_df["timestamp"].max())],
        "train_fraud_rate": round(float(y_train_full.mean()), 4),
        "test_fraud_rate": round(float(y_test.mean()), 4),
        "alert_thresholds": {"low_max": FRAUD_LOW_THRESHOLD, "high_min": FRAUD_HIGH_THRESHOLD},
        "champion_model": champion_key,
        "models": results,
    }
    (REPORTS_DIR / "fraud_evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_fraud] Champion={champion_key} | PR-AUC={results[champion_key]['metrics']['pr_auc']}")
    return summary


if __name__ == "__main__":
    train_fraud_models()
