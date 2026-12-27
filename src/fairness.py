"""Post-hoc fairness auditing across `synthetic_group` cohorts.

Computes True Positive Rate (TPR), False Positive Rate (FPR), Selection Rate,
and disparity gaps across all synthetic audit groups. Documents gaps, possible
causes (e.g., proxy correlations, base-rate differences), and prototype limitations.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

from config.settings import (
    AUDIT_GROUP_COLUMN,
    CREDIT_DEFAULT_THRESHOLD,
    DOCS_DIR,
    REPORTS_DIR,
    ensure_directories,
)


def run_fairness_audit(threshold: float = CREDIT_DEFAULT_THRESHOLD) -> dict[str, Any]:
    """Audit held-out credit test predictions across synthetic_group cohorts."""
    ensure_directories()
    pred_path = REPORTS_DIR / "credit_test_predictions.csv"
    if not pred_path.exists():
        raise FileNotFoundError("credit_test_predictions.csv not found. Run train_credit first.")

    df = pd.read_csv(pred_path)
    y_true_all = df["default_label"].to_numpy(dtype=int)
    y_prob_all = df["default_probability"].to_numpy(dtype=float)
    y_pred_all = (y_prob_all >= threshold).astype(int)

    groups_report: list[dict[str, Any]] = []
    for group_name, grp in df.groupby(AUDIT_GROUP_COLUMN):
        yt = grp["default_label"].to_numpy(dtype=int)
        yp = grp["default_probability"].to_numpy(dtype=float)
        yhat = (yp >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, yhat, labels=[0, 1]).ravel()

        tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        selection_rate = float(yhat.mean())
        base_rate = float(yt.mean())
        auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) == 2 else None

        groups_report.append(
            {
                "synthetic_group": str(group_name),
                "sample_count": int(len(grp)),
                "base_default_rate": round(base_rate, 4),
                "mean_predicted_prob": round(float(yp.mean()), 4),
                "selection_rate": round(selection_rate, 4),
                "tpr": round(tpr, 4),
                "fpr": round(fpr, 4),
                "roc_auc": round(auc, 4) if auc is not None else None,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )

    tprs = [g["tpr"] for g in groups_report]
    fprs = [g["fpr"] for g in groups_report]
    sel_rates = [g["selection_rate"] for g in groups_report]

    tpr_gap = round(float(max(tprs) - min(tprs)), 4)
    fpr_gap = round(float(max(fprs) - min(fprs)), 4)
    selection_gap = round(float(max(sel_rates) - min(sel_rates)), 4)

    # Policy threshold from POL-GOV-001: flag disparity gaps > 0.10
    governance_threshold = 0.10
    gap_flag = bool(tpr_gap > governance_threshold or fpr_gap > governance_threshold)

    overall_tn, overall_fp, overall_fn, overall_tp = confusion_matrix(
        y_true_all, y_pred_all, labels=[0, 1]
    ).ravel()

    report: dict[str, Any] = {
        "audit_type": "post_hoc_credit_fairness",
        "champion_model": str(df["champion_model"].iloc[0]),
        "audit_column": AUDIT_GROUP_COLUMN,
        "excluded_from_training": True,
        "threshold": float(threshold),
        "governance_gap_alert_threshold": governance_threshold,
        "overall": {
            "sample_count": int(len(df)),
            "tpr": round(float(overall_tp / max(1, overall_tp + overall_fn)), 4),
            "fpr": round(float(overall_fp / max(1, overall_fp + overall_tn)), 4),
            "selection_rate": round(float(y_pred_all.mean()), 4),
            "base_default_rate": round(float(y_true_all.mean()), 4),
        },
        "disparity_gaps": {
            "tpr_gap_max_minus_min": tpr_gap,
            "fpr_gap_max_minus_min": fpr_gap,
            "selection_rate_gap_max_minus_min": selection_gap,
            "exceeds_governance_threshold": gap_flag,
        },
        "groups": groups_report,
        "limitations": [
            "All cohorts (`synthetic_group`) are fictional and synthetically generated; results do NOT imply fairness or compliance for real protected classes.",
            "Excluding `synthetic_group` from training removes direct group usage (fairness through unawareness) but does not eliminate indirect proxy correlation via income, debt-to-income, or repayment history.",
            "Subgroup sample sizes on the 20% held-out split introduce sampling variance in TPR/FPR estimates.",
            "Equalizing TPR and FPR simultaneously across groups with differing base rates is mathematically impossible (impossibility theorem of fairness metrics).",
            "Mitigation requires human underwriting oversight, periodic threshold calibration reviews, and formal legal/compliance governance outside this prototype.",
        ],
    }

    (REPORTS_DIR / "fairness_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_fairness_markdown(report)
    print(f"[fairness] TPR gap={tpr_gap:.4f} | FPR gap={fpr_gap:.4f} | Alert={gap_flag}")
    return report


def _write_fairness_markdown(report: dict[str, Any]) -> None:
    lines = [
        "# Fairness Audit Report — Synthetic Credit Risk Evaluation",
        "",
        "> **ADVISORY NOTICE:** This audit uses 100% synthetic `synthetic_group` labels strictly for prototype evaluation. It does **not** certify regulatory compliance, non-discrimination, or production readiness.",
        "",
        f"- **Model Audited:** `{report['champion_model']}`",
        f"- **Audit Column (excluded from training):** `{report['audit_column']}`",
        f"- **Selected Probability Threshold:** `{report['threshold']}`",
        f"- **Governance Gap Threshold (`POL-GOV-001`):** `{report['governance_gap_alert_threshold']}`",
        "",
        "## Disparity Gap Summary",
        "",
        "| Metric | Max - Min Gap | Exceeds 0.10 Threshold? |",
        "| :--- | ---: | :--- |",
        f"| True Positive Rate (TPR) Gap | {report['disparity_gaps']['tpr_gap_max_minus_min']:.4f} | {'YES — Review Required' if report['disparity_gaps']['tpr_gap_max_minus_min'] > 0.10 else 'No'} |",
        f"| False Positive Rate (FPR) Gap | {report['disparity_gaps']['fpr_gap_max_minus_min']:.4f} | {'YES — Review Required' if report['disparity_gaps']['fpr_gap_max_minus_min'] > 0.10 else 'No'} |",
        f"| Selection Rate Gap | {report['disparity_gaps']['selection_rate_gap_max_minus_min']:.4f} | {'Info' } |",
        "",
        "## Group-Level Metrics",
        "",
        "| Cohort | Count | Base Default Rate | Mean Pred Prob | Selection Rate | TPR | FPR | ROC-AUC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for g in report["groups"]:
        auc_str = f"{g['roc_auc']:.4f}" if g["roc_auc"] is not None else "N/A"
        lines.append(
            f"| {g['synthetic_group']} | {g['sample_count']} | {g['base_default_rate']:.4f} | "
            f"{g['mean_predicted_prob']:.4f} | {g['selection_rate']:.4f} | "
            f"{g['tpr']:.4f} | {g['fpr']:.4f} | {auc_str} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation & Recommended Mitigations",
            "",
            "1. **Fairness through unawareness is insufficient alone:** Although `synthetic_group` was strictly stripped prior to model fitting, correlated structural features (`income`, `repayment_history`, `dti_ratio`) and simulated base-rate offsets produce observable cohort differences.",
            "2. **Human-in-the-loop safeguard:** Elevated-risk flags trigger `ENHANCED_MANUAL_REVIEW` or `SENIOR_UNDERWRITER_REVIEW` — never automatic rejection.",
            "3. **Potential mitigations for real deployments:** Group-aware calibration diagnostics, feature auditing for undue proxy risk, regular disparate-impact testing with legal counsel, and structured appeal paths (`POL-UND-003`).",
            "",
            "## Limitations",
            "",
        ]
    )
    for lim in report["limitations"]:
        lines.append(f"- {lim}")

    (DOCS_DIR / "FAIRNESS_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_fairness_audit()
