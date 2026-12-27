"""Multi-tab Gradio analyst UI for the Unified AI Banking Risk & Policy Co-Pilot."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import gradio as gr
import pandas as pd

from config.settings import (
    FRAUD_CHANNELS,
    FRAUD_MERCHANT_CATEGORIES,
    GOVERNANCE_NOTICE,
    REPORTS_DIR,
)
from src.api import registry
from src.db import log_audit_event
from src.rag import get_rag_assistant
from src.train_credit import generate_credit_reason_factors, map_credit_recommendation
from src.train_fraud import generate_fraud_reason_indicators, map_fraud_alert_band


def _screen_transaction(
    tx_id: str,
    amount: float,
    channel: str,
    merchant: str,
    location_change: bool,
    prior_count: int,
    hour_utc: int,
) -> tuple[str, str, str]:
    ts = datetime(2026, 6, 15, int(hour_utc) % 24, 15, 0, tzinfo=timezone.utc).isoformat()
    payload = {
        "transaction_id": tx_id or "TX-UI-001",
        "customer_id": "CUST-UI-SIM",
        "timestamp": ts,
        "amount": float(amount),
        "channel": channel,
        "merchant_category": merchant,
        "location_change": 1 if location_change else 0,
        "prior_count": int(prior_count),
    }
    score = round(registry.predict_fraud_prob(payload), 4)
    band = map_fraud_alert_band(score)
    reasons = generate_fraud_reason_indicators(payload, score)

    event_id = log_audit_event(
        endpoint="gradio:/fraud",
        event_type="fraud_screen",
        model_name=registry.fraud_model_name,
        model_version="1.0.0",
        input_reference_id=payload["transaction_id"],
        risk_or_confidence=score,
        advisory_outcome=f"{band}_ALERT",
    )

    badge = f"### Alert Band: **{band}**  |  Risk Score: **{score:.4f}** (`{registry.fraud_model_name}`)\nAudit ID: `{event_id}`"
    reason_md = "\n".join(f"- {r}" for r in reasons)
    return badge, reason_md, GOVERNANCE_NOTICE


def _review_loan(
    applicant_id: str,
    income: float,
    debt: float,
    loan_amount: float,
    tenure: int,
    repayment_history: float,
) -> tuple[str, str, str]:
    payload = {
        "applicant_id": applicant_id or "APP-UI-001",
        "income": float(income),
        "debt": float(debt),
        "loan_amount": float(loan_amount),
        "tenure": int(tenure),
        "repayment_history": float(repayment_history),
    }
    prob = round(registry.predict_credit_prob(payload), 4)
    rec = map_credit_recommendation(prob)
    factors = generate_credit_reason_factors(payload)

    event_id = log_audit_event(
        endpoint="gradio:/credit",
        event_type="credit_review",
        model_name=registry.credit_model_name,
        model_version="1.0.0",
        input_reference_id=payload["applicant_id"],
        risk_or_confidence=prob,
        advisory_outcome=rec,
    )

    dti = float(debt) / max(1.0, float(income))
    summary = (
        f"### Default Probability: **{prob:.2%}**  |  Recommendation: **{rec}**\n"
        f"Model: `{registry.credit_model_name}` | DTI: **{dti:.1%}** | Audit ID: `{event_id}`\n"
        f"*(Note: `synthetic_group` is strictly excluded from inference.)*"
    )
    factors_md = "\n".join(f"- {f}" for f in factors)
    return summary, factors_md, GOVERNANCE_NOTICE


def _answer_policy(question: str) -> tuple[str, pd.DataFrame, str]:
    rag = get_rag_assistant()
    res = rag.ask(question)

    log_audit_event(
        endpoint="gradio:/ask",
        event_type="policy_query",
        model_name=res["retriever_backend"],
        model_version="1.0.0",
        input_reference_id="POLICY-UI-QA",
        risk_or_confidence=res["confidence"],
        advisory_outcome=res["status"].upper(),
    )

    header = f"**Status:** `{res['status']}` | **Confidence:** `{res['confidence']:.4f}` | **Backend:** `{res['retriever_backend']}`\n\n"
    answer_md = header + res["answer"]
    if res["sources"]:
        src_df = pd.DataFrame(
            [
                {
                    "doc_id": s["doc_id"],
                    "title": s["title"],
                    "category": s["category"],
                    "effective_date": s["effective_date"],
                    "score": s["relevance_score"],
                }
                for s in res["sources"]
            ]
        )
    else:
        src_df = pd.DataFrame(columns=["doc_id", "title", "category", "effective_date", "score"])
    return answer_md, src_df, GOVERNANCE_NOTICE


def _load_metrics_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    fraud_rows = []
    if (REPORTS_DIR / "fraud_evaluation.json").exists():
        f_data = json.loads((REPORTS_DIR / "fraud_evaluation.json").read_text(encoding="utf-8"))
        for key, item in f_data["models"].items():
            m = item["metrics"]
            fraud_rows.append(
                {
                    "Model": item["display_name"],
                    "Champion": "YES" if key == f_data["champion_model"] else "",
                    "Precision": m["precision"],
                    "Recall": m["recall"],
                    "F1": m["f1"],
                    "PR-AUC": m["pr_auc"],
                    "ROC-AUC": m["roc_auc"],
                }
            )

    credit_rows = []
    if (REPORTS_DIR / "credit_evaluation.json").exists():
        c_data = json.loads((REPORTS_DIR / "credit_evaluation.json").read_text(encoding="utf-8"))
        for key, item in c_data["models"].items():
            m = item["metrics"]
            credit_rows.append(
                {
                    "Model": item["display_name"],
                    "Champion": "YES" if key == c_data["champion_model"] else "",
                    "ROC-AUC": m["roc_auc"],
                    "Brier Score": m["brier_score"],
                    "Precision": m["precision"],
                    "Recall": m["recall"],
                    "F1": m["f1"],
                }
            )

    fair_rows = []
    gap_summary = "Run pipeline to generate fairness audit metrics."
    if (REPORTS_DIR / "fairness_audit.json").exists():
        fair = json.loads((REPORTS_DIR / "fairness_audit.json").read_text(encoding="utf-8"))
        for g in fair["groups"]:
            fair_rows.append(
                {
                    "Cohort": g["synthetic_group"],
                    "Samples": g["sample_count"],
                    "Base Rate": g["base_default_rate"],
                    "Selection Rate": g["selection_rate"],
                    "TPR": g["tpr"],
                    "FPR": g["fpr"],
                    "ROC-AUC": g["roc_auc"],
                }
            )
        gaps = fair["disparity_gaps"]
        gap_summary = (
            f"**Disparity Gaps:** TPR Gap = `{gaps['tpr_gap_max_minus_min']:.4f}` | "
            f"FPR Gap = `{gaps['fpr_gap_max_minus_min']:.4f}` | "
            f"Selection Rate Gap = `{gaps['selection_rate_gap_max_minus_min']:.4f}` | "
            f"Exceeds 0.10 Alert Threshold: **`{gaps['exceeds_governance_threshold']}`**"
        )

    return pd.DataFrame(fraud_rows), pd.DataFrame(credit_rows), pd.DataFrame(fair_rows), gap_summary


def build_ui() -> gr.Blocks:
    """Build and return the multi-tab Gradio Blocks application."""
    registry.ensure_loaded()
    fraud_df, credit_df, fair_df, gap_summary = _load_metrics_tables()

    with gr.Blocks(title="Unified AI Banking Risk & Policy Co-Pilot") as demo:
        gr.Markdown(
            "# Unified AI Banking Risk & Policy Co-Pilot\n"
            f"> **{GOVERNANCE_NOTICE}**"
        )

        with gr.Tab("Fraud Screening"):
            gr.Markdown("Enter a **synthetic** transaction to receive an advisory risk score, alert band, and reason indicators.")
            with gr.Row():
                with gr.Column():
                    f_tx = gr.Textbox(label="Transaction ID (synthetic)", value="TX-DEMO-901")
                    f_amt = gr.Number(label="Amount (USD)", value=4200.0)
                    f_ch = gr.Dropdown(label="Channel", choices=FRAUD_CHANNELS, value="wire")
                    f_mc = gr.Dropdown(label="Merchant Category", choices=FRAUD_MERCHANT_CATEGORIES, value="crypto")
                    f_loc = gr.Checkbox(label="Location Change vs. Baseline", value=True)
                    f_prior = gr.Number(label="Prior Transaction Count (causal)", value=1, precision=0)
                    f_hour = gr.Slider(label="Transaction Hour (UTC)", minimum=0, maximum=23, step=1, value=2)
                    f_btn = gr.Button("Screen Transaction", variant="primary")
                with gr.Column():
                    f_out = gr.Markdown(label="Risk Assessment")
                    f_reasons = gr.Markdown(label="Reason Indicators")
                    f_gov = gr.Textbox(label="Governance Notice", value=GOVERNANCE_NOTICE, interactive=False, lines=3)
            f_btn.click(
                _screen_transaction,
                inputs=[f_tx, f_amt, f_ch, f_mc, f_loc, f_prior, f_hour],
                outputs=[f_out, f_reasons, f_gov],
            )

        with gr.Tab("Credit Risk Review"):
            gr.Markdown("Estimate synthetic loan default probability and receive an **advisory** underwriting review tier.")
            with gr.Row():
                with gr.Column():
                    c_id = gr.Textbox(label="Applicant ID (synthetic)", value="APP-DEMO-402")
                    c_inc = gr.Number(label="Annual Income (USD)", value=58000.0)
                    c_debt = gr.Number(label="Existing Debt (USD)", value=26500.0)
                    c_loan = gr.Number(label="Requested Loan Amount (USD)", value=22000.0)
                    c_ten = gr.Slider(label="Loan Tenure (months)", minimum=12, maximum=84, step=12, value=48)
                    c_rep = gr.Slider(label="Repayment History Score [0-1]", minimum=0.0, maximum=1.0, step=0.01, value=0.58)
                    c_btn = gr.Button("Assess Default Risk", variant="primary")
                with gr.Column():
                    c_out = gr.Markdown(label="Underwriting Assessment")
                    c_factors = gr.Markdown(label="Key Risk Factors")
                    c_gov = gr.Textbox(label="Governance Notice", value=GOVERNANCE_NOTICE, interactive=False, lines=3)
            c_btn.click(
                _review_loan,
                inputs=[c_id, c_inc, c_debt, c_loan, c_ten, c_rep],
                outputs=[c_out, c_factors, c_gov],
            )

        with gr.Tab("Policy Assistant (RAG)"):
            gr.Markdown("Ask questions over the fictional banking policy corpus. Out-of-scope queries return an explicit `insufficient_evidence` response.")
            p_q = gr.Textbox(
                label="Policy Question",
                placeholder="e.g., What is the maximum DTI ratio for streamlined personal loan underwriting?",
                lines=2,
            )
            p_btn = gr.Button("Ask Policy Assistant", variant="primary")
            gr.Examples(
                examples=[
                    "What are the three fraud alert bands and required review times?",
                    "How many days do customers have to report an unauthorized card transaction?",
                    "What is the minimum income and DTI threshold for personal loan eligibility?",
                    "What is the current bank mortgage interest rate in Tokyo for 2027?",
                ],
                inputs=p_q,
            )
            p_ans = gr.Markdown(label="Grounded Answer")
            p_src = gr.Dataframe(label="Retrieved Citations", interactive=False)
            p_gov = gr.Textbox(label="Governance Notice", value=GOVERNANCE_NOTICE, interactive=False, lines=3)
            p_btn.click(_answer_policy, inputs=[p_q], outputs=[p_ans, p_src, p_gov])

        with gr.Tab("Models & Fairness Audit"):
            gr.Markdown("### Held-Out Fraud Detection Comparison (Chronological Split)")
            gr.Dataframe(value=fraud_df, interactive=False)
            gr.Markdown("### Held-Out Credit Risk Comparison (Stratified Applicant Split)")
            gr.Dataframe(value=credit_df, interactive=False)
            gr.Markdown("### Post-Hoc Fairness Audit (`synthetic_group` excluded from training)")
            gr.Markdown(gap_summary)
            gr.Dataframe(value=fair_df, interactive=False)

    return demo


if __name__ == "__main__":
    app_ui = build_ui()
    app_ui.launch(server_name="127.0.0.1", server_port=7860, share=False)
