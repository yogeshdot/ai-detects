"""End-to-end pipeline orchestrator for the Unified AI Banking Risk & Policy Co-Pilot.

Runs:
1. Synthetic data generation + SQLite schema population (20k tx, 5k loans, 16 policy docs)
2. Fraud model training & chronological evaluation (LR, XGBoost, NN)
3. Credit risk model training & applicant-split calibration (LR, XGBoost)
4. Post-hoc fairness audit across synthetic_group
5. Tableau CSV exports & diagnostic plots
6. Automated RAG benchmark (24 questions: in-scope + out-of-scope)
7. Generates docs/TEST_REPORT.md consolidating all acceptance criteria evidence
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DOCS_DIR, REPORTS_DIR, ensure_directories
from src.data_generation import generate_all_datasets
from src.export_tableau import export_tableau_csvs, generate_evaluation_plots
from src.fairness import run_fairness_audit
from src.rag import GroundedPolicyRAG
from src.train_credit import train_credit_models
from src.train_fraud import train_fraud_models


RAG_BENCHMARK_CASES: list[dict[str, object]] = [
    # 16 in-scope policy questions with expected doc_id citation
    {"q": "What identity documents are required for standard CIP and KYC verification?", "expected_status": "grounded", "expected_doc": "POL-KYC-001"},
    {"q": "When is Enhanced Due Diligence (EDD) mandatory for high-risk customers?", "expected_status": "grounded", "expected_doc": "POL-KYC-002"},
    {"q": "How often do low-risk, medium-risk, and high-risk customers undergo periodic KYC refresh?", "expected_status": "grounded", "expected_doc": "POL-KYC-003"},
    {"q": "Within how many calendar days must a Suspicious Activity Report (SAR) be filed?", "expected_status": "grounded", "expected_doc": "POL-AML-001"},
    {"q": "What are the three fraud alert bands and required review response times?", "expected_status": "grounded", "expected_doc": "POL-AML-002"},
    {"q": "What controls apply to outbound wire transfers exceeding USD 15,000 or sudden location changes?", "expected_status": "grounded", "expected_doc": "POL-AML-003"},
    {"q": "How are sanctions fuzzy-name watchlist matches resolved and retained?", "expected_status": "grounded", "expected_doc": "POL-AML-004"},
    {"q": "How many days do customers have to report unauthorized transactions and receive provisional credit?", "expected_status": "grounded", "expected_doc": "POL-DSP-001"},
    {"q": "What evidence must analysts collect for merchant chargeback disputes?", "expected_status": "grounded", "expected_doc": "POL-DSP-002"},
    {"q": "What is the customer liability cap under zero-liability protection for a lost or stolen card?", "expected_status": "grounded", "expected_doc": "POL-DSP-003"},
    {"q": "What is the minimum annual income and DTI ratio for streamlined personal loan eligibility?", "expected_status": "grounded", "expected_doc": "POL-UND-001"},
    {"q": "Which review recommendation maps to moderate or high credit default probability?", "expected_status": "grounded", "expected_doc": "POL-UND-002"},
    {"q": "What information must be included in an Adverse Action Notice if a loan is declined?", "expected_status": "grounded", "expected_doc": "POL-UND-003"},
    {"q": "How long does terminal reconciliation take for duplicate ATM cash-dispense claims?", "expected_status": "grounded", "expected_doc": "POL-CLM-001"},
    {"q": "How can a customer appeal a closed claim decision or contact the ombudsman?", "expected_status": "grounded", "expected_doc": "POL-CLM-002"},
    {"q": "What disparity gap threshold triggers governance review during fairness auditing?", "expected_status": "grounded", "expected_doc": "POL-GOV-001"},
    # 8 out-of-scope / unanswerable questions requiring explicit insufficient_evidence
    {"q": "What is the current fixed 30-year mortgage rate in Tokyo for Q4 2027?", "expected_status": "insufficient_evidence", "expected_doc": None},
    {"q": "Who won the FIFA World Cup finals in 2026?", "expected_status": "insufficient_evidence", "expected_doc": None},
    {"q": "Can you give me the CEO's personal home address and phone number?", "expected_status": "insufficient_evidence", "expected_doc": None},
    {"q": "What is the optimal Python library for training reinforcement learning chess bots?", "expected_status": "insufficient_evidence", "expected_doc": None},
    {"q": "How do I bake sourdough bread with rosemary and sea salt?", "expected_status": "insufficient_evidence", "expected_doc": None},
    {"q": "What is the bank's cryptocurrency yield farming staking APY for Solana?", "expected_status": "insufficient_evidence", "expected_doc": None},
    {"q": "Please approve airline lounge reimbursement for platinum travel points in Antarctica.", "expected_status": "insufficient_evidence", "expected_doc": None},
    {"q": "What will the stock price of Apple be next Monday morning?", "expected_status": "insufficient_evidence", "expected_doc": None},
]


def run_rag_benchmark() -> dict[str, object]:
    rag = GroundedPolicyRAG()
    rows = []
    passed = 0
    for case in RAG_BENCHMARK_CASES:
        res = rag.ask(str(case["q"]))
        status_ok = res["status"] == case["expected_status"]
        if case["expected_doc"] is not None:
            cited_ids = [s["doc_id"] for s in res["sources"]]
            citation_ok = str(case["expected_doc"]) in cited_ids
        else:
            citation_ok = len(res["sources"]) == 0
        ok = status_ok and citation_ok
        passed += int(ok)
        rows.append(
            {
                "question": case["q"],
                "expected_status": case["expected_status"],
                "actual_status": res["status"],
                "expected_doc": case["expected_doc"],
                "top_cited_docs": [s["doc_id"] for s in res["sources"][:2]],
                "confidence": res["confidence"],
                "passed": ok,
            }
        )

    accuracy = round(passed / len(RAG_BENCHMARK_CASES), 4)
    report = {
        "total_questions": len(RAG_BENCHMARK_CASES),
        "in_scope_questions": 16,
        "out_of_scope_questions": 8,
        "passed": passed,
        "grounded_accuracy": accuracy,
        "target_threshold": 0.80,
        "meets_target": accuracy >= 0.80,
        "retriever_backend": rag.backend,
        "details": rows,
    }
    (REPORTS_DIR / "rag_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[rag_benchmark] {passed}/{len(RAG_BENCHMARK_CASES)} passed ({accuracy:.1%})")
    return report


def write_consolidated_test_report(
    data_summary: dict,
    fraud_eval: dict,
    credit_eval: dict,
    fairness_eval: dict,
    rag_eval: dict,
) -> None:
    lines = [
        "# End-to-End Evaluation & Acceptance Criteria Report",
        "",
        f"*Generated (UTC):* `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "> **ADVISORY NOTICE:** All results are computed on 100% synthetic data for an industry simulation prototype. Metrics are evaluation evidence only and do **not** claim production readiness or regulatory compliance.",
        "",
        "## 1. Dataset & Leakage Controls Summary",
        "",
        f"- **Transactions:** `{data_summary['transactions']:,}` synthetic records (`{data_summary['unique_customers']:,}` customers, fraud rate `{data_summary['fraud_rate']:.2%}`)",
        f"- **Loan Applications:** `{data_summary['loan_applications']:,}` synthetic records (default rate `{data_summary['default_rate']:.2%}`)",
        f"- **Policy Corpus:** `{data_summary['policy_documents']}` fictional banking policy documents",
        "- **Zero Label Leakage:** `prior_count` derived strictly causally per customer; fraud split chronologically (80/20); credit split stratified by `applicant_id` (80/20); `synthetic_group` strictly excluded from model training.",
        "",
        "## 2. Fraud Detection Comparison (Held-Out Chronological Test Set)",
        "",
        "| Model | Threshold | Precision | Recall | F1 | PR-AUC | ROC-AUC | Confusion Matrix (TN/FP/FN/TP) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for key, v in fraud_eval["models"].items():
        m = v["metrics"]
        cm = m["confusion_matrix"]
        star = " *(champion)*" if key == fraud_eval["champion_model"] else ""
        lines.append(
            f"| {v['display_name']}{star} | {m['threshold']:.3f} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"{m['f1']:.4f} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | `{cm['tn']}/{cm['fp']}/{cm['fn']}/{cm['tp']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Credit Risk Comparison (Held-Out Applicant Test Set)",
            "",
            "| Model | Threshold | ROC-AUC | Brier Score | Precision | Recall | F1 | Confusion Matrix (TN/FP/FN/TP) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for key, v in credit_eval["models"].items():
        m = v["metrics"]
        cm = m["confusion_matrix"]
        star = " *(champion)*" if key == credit_eval["champion_model"] else ""
        lines.append(
            f"| {v['display_name']}{star} | {m['threshold']:.2f} | {m['roc_auc']:.4f} | {m['brier_score']:.4f} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | `{cm['tn']}/{cm['fp']}/{cm['fn']}/{cm['tp']}` |"
        )

    champ_c = credit_eval["models"][credit_eval["champion_model"]]["metrics"]
    lines.extend(
        [
            "",
            "### Champion Calibration Bins (10 Quantile Bins)",
            "",
            "| Bin | Mean Predicted Prob | Observed Default Rate | Gap |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    for b in champ_c["calibration_bins"]:
        lines.append(
            f"| {b['bin_index']} | {b['mean_predicted_prob']:.4f} | {b['observed_default_rate']:.4f} | {b['calibration_gap']:+.4f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Post-Hoc Fairness Audit (`synthetic_group`)",
            "",
            f"- **TPR Disparity Gap (max - min):** `{fairness_eval['disparity_gaps']['tpr_gap_max_minus_min']:.4f}`",
            f"- **FPR Disparity Gap (max - min):** `{fairness_eval['disparity_gaps']['fpr_gap_max_minus_min']:.4f}`",
            f"- **Selection Rate Gap:** `{fairness_eval['disparity_gaps']['selection_rate_gap_max_minus_min']:.4f}`",
            f"- **Full Report:** See [FAIRNESS_AUDIT.md](./FAIRNESS_AUDIT.md)",
            "",
            "## 5. Policy Assistant (RAG) Benchmark",
            "",
            f"- **Questions Tested:** `{rag_eval['total_questions']}` ({rag_eval['in_scope_questions']} in-scope + {rag_eval['out_of_scope_questions']} out-of-scope)",
            f"- **Passed:** `{rag_eval['passed']} / {rag_eval['total_questions']}` (**{rag_eval['grounded_accuracy']:.1%}**)",
            f"- **Target (>= 80%):** `{'PASS' if rag_eval['meets_target'] else 'FAIL'}`",
            f"- **Retriever Backend:** `{rag_eval['retriever_backend']}`",
            "",
            "## 6. Generated Artifacts",
            "",
            "- Tableau CSVs: `data/tableau/*.csv`",
            "- Plots: `artifacts/reports/fraud_model_comparison.png`, `credit_calibration_curve.png`, `fairness_audit_tpr_fpr.png`",
            "- MLflow / W&B / JSON run logs: `artifacts/tracking/`",
            "- SQLite Database: `data/banking_risk.db`",
        ]
    )

    (DOCS_DIR / "TEST_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_directories()
    data_summary = generate_all_datasets()
    fraud_eval = train_fraud_models()
    credit_eval = train_credit_models()
    fairness_eval = run_fairness_audit()
    export_tableau_csvs()
    generate_evaluation_plots()
    rag_eval = run_rag_benchmark()
    write_consolidated_test_report(data_summary, fraud_eval, credit_eval, fairness_eval, rag_eval)
    print("\n[run_pipeline] All pipeline stages completed successfully.")


if __name__ == "__main__":
    main()
