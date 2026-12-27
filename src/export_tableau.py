"""Export Tableau-ready CSV datasets and matplotlib evaluation visualizations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config.settings import REPORTS_DIR, TABLEAU_DIR, ensure_directories


def export_tableau_csvs() -> dict[str, str]:
    """Generate clean, analysis-ready CSV exports for Tableau dashboards."""
    ensure_directories()
    exported: dict[str, str] = {}

    fraud_pred_path = REPORTS_DIR / "fraud_test_predictions.csv"
    fraud_eval_path = REPORTS_DIR / "fraud_evaluation.json"
    credit_eval_path = REPORTS_DIR / "credit_evaluation.json"
    credit_pred_path = REPORTS_DIR / "credit_test_predictions.csv"
    fairness_path = REPORTS_DIR / "fairness_audit.json"

    # 1. Alert volumes (daily/channel/band aggregation for Tableau)
    if fraud_pred_path.exists():
        f_pred = pd.read_csv(fraud_pred_path)
        f_pred["date"] = pd.to_datetime(f_pred["timestamp"], utc=True).dt.strftime("%Y-%m-%d")
        alerts = (
            f_pred.groupby(["date", "channel", "alert_band"], as_index=False)
            .agg(
                transaction_count=("transaction_id", "count"),
                fraud_count=("fraud_label", "sum"),
                mean_risk_score=("risk_score", "mean"),
                total_amount=("amount", "sum"),
            )
        )
        alerts["mean_risk_score"] = alerts["mean_risk_score"].round(4)
        alerts["total_amount"] = alerts["total_amount"].round(2)
        p = TABLEAU_DIR / "alert_volumes.csv"
        alerts.to_csv(p, index=False)
        exported["alert_volumes"] = str(p)

        # 2. Risk distributions (histogram bins for both fraud & credit)
        bins = np.linspace(0.0, 1.0, 11)
        labels = [f"{bins[i]:.1f}-{bins[i+1]:.1f}" for i in range(10)]
        f_hist = pd.DataFrame(
            {
                "score_bin": pd.cut(f_pred["risk_score"], bins=bins, labels=labels, include_lowest=True),
                "fraud_label": f_pred["fraud_label"],
            }
        )
        f_dist = (
            f_hist.groupby("score_bin", observed=False, as_index=False)
            .agg(record_count=("fraud_label", "count"), positive_count=("fraud_label", "sum"))
        )
        f_dist["task"] = "fraud_detection"

        if credit_pred_path.exists():
            c_pred = pd.read_csv(credit_pred_path)
            c_hist = pd.DataFrame(
                {
                    "score_bin": pd.cut(c_pred["default_probability"], bins=bins, labels=labels, include_lowest=True),
                    "default_label": c_pred["default_label"],
                }
            )
            c_dist = (
                c_hist.groupby("score_bin", observed=False, as_index=False)
                .agg(record_count=("default_label", "count"), positive_count=("default_label", "sum"))
            )
            c_dist["task"] = "credit_risk"
            dist_df = pd.concat([f_dist, c_dist], ignore_index=True)
        else:
            dist_df = f_dist

        p = TABLEAU_DIR / "risk_distributions.csv"
        dist_df.to_csv(p, index=False)
        exported["risk_distributions"] = str(p)

    # 3. Fraud model comparison CSV
    if fraud_eval_path.exists():
        f_eval = json.loads(fraud_eval_path.read_text(encoding="utf-8"))
        rows = []
        for k, v in f_eval["models"].items():
            m = v["metrics"]
            cm = m["confusion_matrix"]
            rows.append(
                {
                    "model_key": k,
                    "display_name": v["display_name"],
                    "is_champion": k == f_eval["champion_model"],
                    "threshold": m["threshold"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "pr_auc": m["pr_auc"],
                    "roc_auc": m["roc_auc"],
                    "tn": cm["tn"],
                    "fp": cm["fp"],
                    "fn": cm["fn"],
                    "tp": cm["tp"],
                }
            )
        p = TABLEAU_DIR / "fraud_model_comparison.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        exported["fraud_model_comparison"] = str(p)

    # 4. Credit model comparison & calibration bins CSVs
    if credit_eval_path.exists():
        c_eval = json.loads(credit_eval_path.read_text(encoding="utf-8"))
        comp_rows = []
        cal_rows = []
        for k, v in c_eval["models"].items():
            m = v["metrics"]
            cm = m["confusion_matrix"]
            comp_rows.append(
                {
                    "model_key": k,
                    "display_name": v["display_name"],
                    "is_champion": k == c_eval["champion_model"],
                    "threshold": m["threshold"],
                    "roc_auc": m["roc_auc"],
                    "brier_score": m["brier_score"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "tn": cm["tn"],
                    "fp": cm["fp"],
                    "fn": cm["fn"],
                    "tp": cm["tp"],
                }
            )
            for b in m["calibration_bins"]:
                cal_rows.append({"model_key": k, **b})

        p_comp = TABLEAU_DIR / "credit_model_comparison.csv"
        p_cal = TABLEAU_DIR / "credit_calibration_bins.csv"
        pd.DataFrame(comp_rows).to_csv(p_comp, index=False)
        pd.DataFrame(cal_rows).to_csv(p_cal, index=False)
        exported["credit_model_comparison"] = str(p_comp)
        exported["credit_calibration_bins"] = str(p_cal)

    # 5. Fairness audit CSV
    if fairness_path.exists():
        fair = json.loads(fairness_path.read_text(encoding="utf-8"))
        fair_df = pd.DataFrame(fair["groups"])
        fair_df["tpr_gap_overall"] = fair["disparity_gaps"]["tpr_gap_max_minus_min"]
        fair_df["fpr_gap_overall"] = fair["disparity_gaps"]["fpr_gap_max_minus_min"]
        fair_df["threshold"] = fair["threshold"]
        p = TABLEAU_DIR / "fairness_audit_metrics.csv"
        fair_df.to_csv(p, index=False)
        exported["fairness_audit_metrics"] = str(p)

    print(f"[export_tableau] Exported {len(exported)} Tableau CSV files to {TABLEAU_DIR}")
    return exported


def generate_evaluation_plots() -> list[str]:
    """Generate clean diagnostic plots saved under artifacts/reports/."""
    ensure_directories()
    saved: list[str] = []

    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.25})

    # Plot 1: Fraud Model Comparison (PR-AUC, F1, Precision, Recall)
    f_eval_path = REPORTS_DIR / "fraud_evaluation.json"
    if f_eval_path.exists():
        f_eval = json.loads(f_eval_path.read_text(encoding="utf-8"))
        names = [v["display_name"].replace(" (sklearn_mlp_classifier_fallback)", "\n(MLP)") for v in f_eval["models"].values()]
        metrics_keys = ["pr_auc", "precision", "recall", "f1"]
        x = np.arange(len(names))
        width = 0.18
        fig, ax = plt.subplots(figsize=(9, 4.8))
        for i, mk in enumerate(metrics_keys):
            vals = [v["metrics"][mk] for v in f_eval["models"].values()]
            ax.bar(x + (i - 1.5) * width, vals, width, label=mk.upper().replace("_", "-"))
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title("Fraud Detection — Held-Out Chronological Test Comparison")
        ax.legend(ncol=4, loc="upper right", fontsize=8)
        fig.tight_layout()
        out = REPORTS_DIR / "fraud_model_comparison.png"
        fig.savefig(out)
        plt.close(fig)
        saved.append(str(out))

    # Plot 2: Credit Risk Calibration Curve
    c_eval_path = REPORTS_DIR / "credit_evaluation.json"
    if c_eval_path.exists():
        c_eval = json.loads(c_eval_path.read_text(encoding="utf-8"))
        fig, ax = plt.subplots(figsize=(6.5, 5.2))
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect Calibration")
        for k, v in c_eval["models"].items():
            bins = v["metrics"]["calibration_bins"]
            xs = [b["mean_predicted_prob"] for b in bins]
            ys = [b["observed_default_rate"] for b in bins]
            ax.plot(xs, ys, marker="o", label=f"{v['display_name']} (Brier={v['metrics']['brier_score']:.3f})")
        ax.set_xlabel("Mean Predicted Default Probability")
        ax.set_ylabel("Observed Default Rate")
        ax.set_title("Credit Risk Calibration Curve (10 Quantile Bins)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        out = REPORTS_DIR / "credit_calibration_curve.png"
        fig.savefig(out)
        plt.close(fig)
        saved.append(str(out))

    # Plot 3: Fairness Audit (TPR & FPR by synthetic_group)
    fair_path = REPORTS_DIR / "fairness_audit.json"
    if fair_path.exists():
        fair = json.loads(fair_path.read_text(encoding="utf-8"))
        grps = [g["synthetic_group"] for g in fair["groups"]]
        tprs = [g["tpr"] for g in fair["groups"]]
        fprs = [g["fpr"] for g in fair["groups"]]
        x = np.arange(len(grps))
        width = 0.34
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        ax.bar(x - width / 2, tprs, width, label="TPR (Recall)")
        ax.bar(x + width / 2, fprs, width, label="FPR (False Alarm Rate)")
        ax.set_xticks(x)
        ax.set_xticklabels(grps)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Rate")
        ax.set_title(
            f"Credit Fairness Audit (synthetic_group excluded from training)\n"
            f"TPR Gap={fair['disparity_gaps']['tpr_gap_max_minus_min']:.3f} | "
            f"FPR Gap={fair['disparity_gaps']['fpr_gap_max_minus_min']:.3f}"
        )
        ax.legend()
        fig.tight_layout()
        out = REPORTS_DIR / "fairness_audit_tpr_fpr.png"
        fig.savefig(out)
        plt.close(fig)
        saved.append(str(out))

    print(f"[export_tableau] Generated {len(saved)} plots under {REPORTS_DIR}")
    return saved


if __name__ == "__main__":
    export_tableau_csvs()
    generate_evaluation_plots()
