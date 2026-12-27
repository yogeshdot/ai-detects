# End-to-End Evaluation & Acceptance Criteria Report

*Generated (UTC):* `2026-12-25T16:21:55.179205+00:00`

> **ADVISORY NOTICE:** All results are computed on 100% synthetic data for an industry simulation prototype. Metrics are evaluation evidence only and do **not** claim production readiness or regulatory compliance.

## 1. Dataset & Leakage Controls Summary

- **Transactions:** `20,000` synthetic records (`2,500` customers, fraud rate `5.75%`)
- **Loan Applications:** `5,000` synthetic records (default rate `23.38%`)
- **Policy Corpus:** `16` fictional banking policy documents
- **Zero Label Leakage:** `prior_count` derived strictly causally per customer; fraud split chronologically (80/20); credit split stratified by `applicant_id` (80/20); `synthetic_group` strictly excluded from model training.

## 2. Fraud Detection Comparison (Held-Out Chronological Test Set)

| Model | Threshold | Precision | Recall | F1 | PR-AUC | ROC-AUC | Confusion Matrix (TN/FP/FN/TP) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Logistic Regression (Baseline) | 0.810 | 0.3788 | 0.4360 | 0.4054 | 0.4215 | 0.8724 | `3705/123/97/75` |
| XGBoost Classifier *(champion)* | 0.680 | 0.4555 | 0.5058 | 0.4793 | 0.4992 | 0.8747 | `3724/104/85/87` |
| Neural Network (sklearn_mlp_classifier_fallback) | 0.230 | 0.4607 | 0.5116 | 0.4848 | 0.4847 | 0.8753 | `3725/103/84/88` |

## 3. Credit Risk Comparison (Held-Out Applicant Test Set)

| Model | Threshold | ROC-AUC | Brier Score | Precision | Recall | F1 | Confusion Matrix (TN/FP/FN/TP) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Logistic Regression (Baseline) | 0.35 | 0.8473 | 0.1200 | 0.6032 | 0.6496 | 0.6255 | `666/100/82/152` |
| XGBoost Classifier *(champion)* | 0.35 | 0.8509 | 0.1147 | 0.6491 | 0.6325 | 0.6407 | `686/80/86/148` |

### Champion Calibration Bins (10 Quantile Bins)

| Bin | Mean Predicted Prob | Observed Default Rate | Gap |
| ---: | ---: | ---: | ---: |
| 1 | 0.0231 | 0.0200 | -0.0031 |
| 2 | 0.0401 | 0.0400 | -0.0001 |
| 3 | 0.0569 | 0.0800 | +0.0231 |
| 4 | 0.0788 | 0.0500 | -0.0288 |
| 5 | 0.1070 | 0.1100 | +0.0030 |
| 6 | 0.1482 | 0.1600 | +0.0118 |
| 7 | 0.2167 | 0.2200 | +0.0033 |
| 8 | 0.3256 | 0.2500 | -0.0756 |
| 9 | 0.5378 | 0.5900 | +0.0522 |
| 10 | 0.8262 | 0.8200 | -0.0062 |

## 4. Post-Hoc Fairness Audit (`synthetic_group`)

- **TPR Disparity Gap (max - min):** `0.0700`
- **FPR Disparity Gap (max - min):** `0.0919`
- **Selection Rate Gap:** `0.0885`
- **Full Report:** See [FAIRNESS_AUDIT.md](./FAIRNESS_AUDIT.md)

## 5. Policy Assistant (RAG) Benchmark

- **Questions Tested:** `24` (16 in-scope + 8 out-of-scope)
- **Passed:** `24 / 24` (**100.0%**)
- **Target (>= 80%):** `PASS`
- **Retriever Backend:** `hybrid_tfidf_cosine`

## 6. Generated Artifacts

- Tableau CSVs: `data/tableau/*.csv`
- Plots: `artifacts/reports/fraud_model_comparison.png`, `credit_calibration_curve.png`, `fairness_audit_tpr_fpr.png`
- MLflow / W&B / JSON run logs: `artifacts/tracking/`
- SQLite Database: `data/banking_risk.db`
