"""Synthetic data generation for Fraud Detection, Credit Risk, and Policy RAG.

GOVERNANCE CONSTRAINTS:
- 100% synthetic data. Zero real PII.
- Fraud `prior_count` is computed strictly causally from earlier chronological
  events for the same customer_id (zero future/label leakage).
- Credit `synthetic_group` is generated for post-hoc fairness auditing ONLY and
  is strictly excluded from model training features.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.settings import (
    AUDIT_GROUP_COLUMN,
    FRAUD_CHANNELS,
    FRAUD_MERCHANT_CATEGORIES,
    N_CUSTOMERS,
    N_LOAN_APPLICATIONS,
    N_TRANSACTIONS,
    POLICY_CORPUS_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    SYNTHETIC_AUDIT_GROUPS,
    ensure_directories,
)
from src.db import init_db, write_dataframe


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_transactions(
    n_records: int = N_TRANSACTIONS,
    n_customers: int = N_CUSTOMERS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate synthetic transactions with strictly causal `prior_count`.

    Events are sorted chronologically first, and `prior_count` is derived via
    cumulative count per customer strictly preceding the current event
    (equivalent to SQL COUNT(*) OVER (PARTITION BY customer_id ORDER BY timestamp
    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)).
    """
    rng = np.random.default_rng(seed)

    # 1. Assign customers and chronological timestamps over a 180-day window
    customer_ids = [f"CUST-{i:05d}" for i in rng.integers(1, n_customers + 1, size=n_records)]
    start_ts = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    offsets_seconds = np.sort(rng.integers(0, 180 * 86_400, size=n_records))
    timestamps = [start_ts + timedelta(seconds=int(s)) for s in offsets_seconds]
    ts_iso = [t.isoformat() for t in timestamps]
    hours = np.array([t.hour for t in timestamps], dtype=np.float64)

    # 2. Sample behavioral features
    channel_probs = [0.34, 0.28, 0.10, 0.08, 0.20]
    channels = rng.choice(FRAUD_CHANNELS, size=n_records, p=channel_probs)

    merchant_probs = [0.22, 0.24, 0.10, 0.06, 0.12, 0.14, 0.07, 0.05]
    merchants = rng.choice(FRAUD_MERCHANT_CATEGORIES, size=n_records, p=merchant_probs)

    # Amounts vary realistically by merchant category
    merchant_scale = {
        "grocery": 4.0,
        "retail": 4.5,
        "travel": 6.1,
        "crypto": 6.4,
        "electronics": 5.8,
        "dining": 3.7,
        "utility": 4.6,
        "gaming": 4.2,
    }
    scales = np.array([merchant_scale[m] for m in merchants])
    raw_amounts = rng.lognormal(mean=scales, sigma=0.75)
    # Occasional high-value outliers
    spike_mask = rng.random(n_records) < 0.03
    raw_amounts[spike_mask] *= rng.uniform(3.0, 7.5, size=int(spike_mask.sum()))
    amounts = np.round(np.clip(raw_amounts, 1.50, 25_000.0), 2)

    location_change = rng.binomial(1, p=0.14, size=n_records).astype(int)

    # 3. Assemble sorted frame and compute strictly causal prior_count
    df = pd.DataFrame(
        {
            "transaction_id": [f"TX-{i + 1:06d}" for i in range(n_records)],
            "customer_id": customer_ids,
            "timestamp": ts_iso,
            "amount": amounts,
            "channel": channels,
            "merchant_category": merchants,
            "location_change": location_change,
        }
    )
    # Enforce strict chronological sort before causal aggregation
    df = df.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)
    df["prior_count"] = df.groupby("customer_id").cumcount().astype(int)
    df["transaction_id"] = [f"TX-{i + 1:06d}" for i in range(len(df))]

    # 4. Generate realistic fraud label (~4-5% base rate) driven by observable signals
    #    (NO future information and NO target leakage)
    high_risk_channel = np.isin(df["channel"].to_numpy(), ["online", "wire"]).astype(np.float64)
    high_risk_merchant = np.isin(df["merchant_category"].to_numpy(), ["crypto", "electronics", "gaming"]).astype(np.float64)
    night_hour = ((hours >= 0) & (hours <= 5)).astype(np.float64)
    log_amt = np.log1p(df["amount"].to_numpy())
    low_history = (df["prior_count"].to_numpy() <= 2).astype(np.float64)
    loc_chg = df["location_change"].to_numpy(dtype=np.float64)

    # Non-linear interaction term so XGBoost / NN genuinely outperform linear baseline
    wire_loc_combo = ((df["channel"].to_numpy() == "wire") & (loc_chg == 1)).astype(np.float64)
    crypto_night_amt = ((df["merchant_category"].to_numpy() == "crypto") & (log_amt > 6.0) & (night_hour == 1)).astype(np.float64)
    online_high_new = ((df["channel"].to_numpy() == "online") & (low_history == 1) & (log_amt > 5.5)).astype(np.float64)
    elec_loc_high = ((df["merchant_category"].to_numpy() == "electronics") & (loc_chg == 1) & (log_amt > 6.2)).astype(np.float64)
    gaming_night_loc = ((df["merchant_category"].to_numpy() == "gaming") & (night_hour == 1) & (loc_chg == 1)).astype(np.float64)

    logit = (
        -5.65
        + 0.72 * (log_amt - 4.8)
        + 1.05 * high_risk_channel
        + 0.95 * high_risk_merchant
        + 1.75 * loc_chg
        + 0.90 * night_hour
        + 0.45 * low_history
        + 2.60 * wire_loc_combo
        + 2.95 * crypto_night_amt
        + 2.15 * online_high_new
        + 2.25 * elec_loc_high
        + 1.90 * gaming_night_loc
        + rng.normal(0.0, 0.25, size=len(df))
    )
    probs = _sigmoid(logit)
    df["fraud_label"] = rng.binomial(1, probs).astype(int)

    # Return strictly ordered schema columns
    cols = [
        "transaction_id",
        "customer_id",
        "timestamp",
        "amount",
        "channel",
        "merchant_category",
        "location_change",
        "prior_count",
        "fraud_label",
    ]
    return df[cols]


def generate_loan_applications(
    n_records: int = N_LOAN_APPLICATIONS,
    seed: int = RANDOM_SEED + 1,
) -> pd.DataFrame:
    """Generate synthetic loan applications with an audit-only `synthetic_group`.

    `synthetic_group` simulates distinct demographic/regional cohorts with
    mild structural differences in income/debt distributions and base rates
    so that the post-hoc fairness audit can meaningfully detect, quantify, and
    document TPR/FPR disparity gaps without using the group as a model feature.
    """
    rng = np.random.default_rng(seed)

    group_probs = [0.42, 0.28, 0.18, 0.12]
    groups = rng.choice(SYNTHETIC_AUDIT_GROUPS, size=n_records, p=group_probs)

    # Subtle cohort distributional offsets (realistic stress-test for fairness audit)
    income_mult = {"Group_A": 1.08, "Group_B": 0.96, "Group_C": 0.88, "Group_D": 0.92}
    repay_shift = {"Group_A": 0.03, "Group_B": 0.00, "Group_C": -0.05, "Group_D": -0.02}
    base_shift = {"Group_A": -0.15, "Group_B": 0.05, "Group_C": 0.28, "Group_D": 0.10}

    mult_arr = np.array([income_mult[g] for g in groups])
    shift_arr = np.array([repay_shift[g] for g in groups])
    base_arr = np.array([base_shift[g] for g in groups])

    income = np.round(np.clip(rng.lognormal(mean=10.95, sigma=0.52, size=n_records) * mult_arr, 18_000, 350_000), 2)
    debt_ratio = np.clip(rng.beta(2.2, 4.3, size=n_records), 0.02, 0.95)
    debt = np.round(income * debt_ratio, 2)

    loan_to_income = np.clip(rng.lognormal(mean=-0.95, sigma=0.48, size=n_records), 0.05, 1.80)
    loan_amount = np.round(np.clip(income * loan_to_income, 2_500, 250_000), 2)

    tenure_choices = np.array([12, 24, 36, 48, 60, 72, 84])
    tenure = rng.choice(tenure_choices, size=n_records, p=[0.08, 0.14, 0.24, 0.18, 0.20, 0.10, 0.06]).astype(int)

    raw_repay = rng.beta(5.2, 1.8, size=n_records) + shift_arr
    repayment_history = np.round(np.clip(raw_repay, 0.05, 1.00), 4)

    dti = debt / income
    lti = loan_amount / income
    annual_installment_proxy = (loan_amount / (tenure / 12.0)) / income

    # Non-linear risk surface so XGBoost captures interactions beyond LR
    stress_combo = ((dti > 0.43) & (repayment_history < 0.68)).astype(np.float64)
    high_payment_burden = (annual_installment_proxy > 0.35).astype(np.float64)
    severe_leverage = ((dti > 0.50) & (lti > 0.65)).astype(np.float64)

    logit = (
        -2.20
        + 4.10 * (dti - 0.33)
        + 2.15 * (lti - 0.40)
        + 1.25 * high_payment_burden
        - 5.20 * (repayment_history - 0.74)
        + 0.015 * (tenure - 36.0)
        + 1.85 * stress_combo
        + 1.30 * severe_leverage
        + base_arr
        + rng.normal(0.0, 0.30, size=len(groups))
    )
    default_prob = _sigmoid(logit)
    default_label = rng.binomial(1, default_prob).astype(int)

    df = pd.DataFrame(
        {
            "applicant_id": [f"APP-{i + 1:05d}" for i in range(n_records)],
            "income": income,
            "debt": debt,
            "loan_amount": loan_amount,
            "tenure": tenure,
            "repayment_history": repayment_history,
            "default_label": default_label,
            AUDIT_GROUP_COLUMN: groups,
        }
    )
    return df


def get_policy_documents() -> list[dict[str, Any]]:
    """Return 16 fictional banking policy documents covering KYC, AML/Fraud,
    Disputes, Loan Eligibility/Underwriting, Claims FAQs, and AI Governance.
    """
    return [
        {
            "doc_id": "POL-KYC-001",
            "title": "Customer Identification Program & KYC Verification Standard",
            "category": "kyc",
            "effective_date": "2026-01-15",
            "version": "2.1",
            "content": (
                "All new retail and small-business applicants must complete Customer Identification Program (CIP) "
                "verification before account activation. Required identity elements include full legal name, "
                "date of birth, residential address, and a government-issued tax or identity number. "
                "Standard verification uses two independent documents: one primary photo ID (passport, national ID, "
                "or driver's license) and one proof of address issued within the last 90 days (utility bill, "
                "lease agreement, or bank statement). Unverified accounts remain restricted to read-only access "
                "until verification succeeds within 30 calendar days."
            ),
        },
        {
            "doc_id": "POL-KYC-002",
            "title": "Enhanced Due Diligence (EDD) for High-Risk Customers",
            "category": "kyc",
            "effective_date": "2026-02-01",
            "version": "1.8",
            "content": (
                "Enhanced Due Diligence (EDD) is mandatory for Politically Exposed Persons (PEPs), customers "
                "linked to elevated-risk jurisdictions, non-face-to-face corporate onboarding, or accounts "
                "with expected monthly inflows exceeding USD 50,000. EDD requires documented source of wealth, "
                "source of funds verification, senior compliance officer sign-off prior to approval, and annual "
                "periodic KYC refresh instead of the standard 36-month cycle."
            ),
        },
        {
            "doc_id": "POL-KYC-003",
            "title": "Periodic KYC Refresh & Expired Document Handling",
            "category": "kyc",
            "effective_date": "2026-03-01",
            "version": "1.3",
            "content": (
                "Low-risk customers undergo periodic KYC refresh every 36 months, medium-risk customers every "
                "24 months, and high-risk customers every 12 months. Customers receive automated renewal notices "
                "60, 30, and 7 days before an identity document expires. If refreshed documents are not submitted "
                "within 15 days past expiration, outbound wire transfers are placed under manual compliance hold "
                "pending analyst review; essential bill payments are not automatically terminated without notice."
            ),
        },
        {
            "doc_id": "POL-AML-001",
            "title": "AML Monitoring & Suspicious Activity Escalation Procedure",
            "category": "aml_fraud",
            "effective_date": "2026-01-10",
            "version": "3.0",
            "content": (
                "Automated monitoring systems generate advisory alerts for analysts and never independently "
                "file regulatory reports or permanently close accounts. Analysts must triage Level 1 alerts "
                "within 24 business hours. Escalated alerts move to Level 2 AML Investigation, which completes "
                "disposition within 5 business days. Where suspicious activity meets reporting thresholds "
                "(including structuring just below USD 10,000 or rapid layered transfers), the Compliance Officer "
                "must file a Suspicious Activity Report (SAR) within 30 calendar days of initial detection. "
                "Staff are strictly prohibited from tipping off customers about an active SAR investigation."
            ),
        },
        {
            "doc_id": "POL-AML-002",
            "title": "Transaction Fraud Alert Bands & Human-in-the-Loop Triage",
            "category": "aml_fraud",
            "effective_date": "2026-02-15",
            "version": "2.4",
            "content": (
                "Fraud model scores are mapped into three advisory alert bands. LOW (score below 0.30) indicates "
                "standard processing with passive audit logging. MEDIUM (score from 0.30 to 0.69) triggers analyst "
                "queue review and optional step-up customer confirmation such as one-time passcode verification. "
                "HIGH (score 0.70 or above) requires urgent manual analyst review within 15 minutes for wire or "
                "crypto-related transactions and 2 hours for card-not-present alerts. Under governance policy, "
                "the AI co-pilot must not automatically block payments without analyst authorization."
            ),
        },
        {
            "doc_id": "POL-AML-003",
            "title": "Wire Transfer & Cross-Border Velocity Controls",
            "category": "aml_fraud",
            "effective_date": "2026-01-20",
            "version": "1.6",
            "content": (
                "Outbound wire transfers exceeding USD 15,000 or exhibiting a sudden location change relative "
                "to the customer's prior transaction history are flagged for dual-control analyst verification. "
                "First-time beneficiaries on accounts with fewer than 3 prior transactions require verbal callback "
                "confirmation using the customer's verified phone number on file. Crypto-exchange transfers "
                "initiated between 00:00 and 05:00 UTC above USD 2,500 receive elevated reason indicator flags."
            ),
        },
        {
            "doc_id": "POL-AML-004",
            "title": "Sanctions Screening & Watchlist Match Resolution",
            "category": "aml_fraud",
            "effective_date": "2026-02-20",
            "version": "2.0",
            "content": (
                "All wire transfers and new onboarding records are screened against fictionalized consolidated "
                "sanctions watchlists in this prototype environment. Potential fuzzy-name matches above 0.85 "
                "similarity are routed to a specialist analyst queue for secondary identifier comparison "
                "(date of birth, nationality, and document ID). False positives must be documented with written "
                "rationale and retained in the audit log for 7 years. Confirmed matches escalate immediately "
                "to the Chief Compliance Officer."
            ),
        },
        {
            "doc_id": "POL-DSP-001",
            "title": "Unauthorized Transaction Dispute Handling Policy",
            "category": "dispute",
            "effective_date": "2026-01-25",
            "version": "2.2",
            "content": (
                "Customers must report suspected unauthorized card or electronic transactions within 60 calendar "
                "days of the statement date. The bank acknowledges all dispute claims within 2 business days. "
                "For eligible retail debit and credit card disputes, provisional credit may be issued within "
                "10 business days while investigation continues. Standard dispute resolution completes within "
                "45 calendar days, or up to 90 calendar days for international or cross-border transactions. "
                "Customers receive written confirmation of the final outcome and appeal instructions."
            ),
        },
        {
            "doc_id": "POL-DSP-002",
            "title": "Merchant Chargeback Evidence & Arbitration Rules",
            "category": "dispute",
            "effective_date": "2026-03-05",
            "version": "1.5",
            "content": (
                "When processing merchant chargebacks, analysts must collect transaction receipts, delivery "
                "confirmation, IP or device geolocation logs, and prior communication history between the "
                "customer and merchant. Duplicate billing and goods-not-received disputes require at least "
                "one documented attempt by the customer to contact the merchant prior to chargeback filing, "
                "except in confirmed fraud cases. Pre-arbitration escalations must be reviewed by a senior "
                "Dispute Resolution Manager within 5 business days."
            ),
        },
        {
            "doc_id": "POL-DSP-003",
            "title": "Customer Liability & Zero-Liability Protection FAQ",
            "category": "dispute",
            "effective_date": "2026-02-10",
            "version": "1.4",
            "content": (
                "Under the bank's simulated zero-liability protection guideline, customers who report a lost "
                "or stolen card within 2 business days incur USD 0 liability for verified unauthorized charges. "
                "Reports submitted after 2 business days but within 60 days carry a maximum statutory cap of "
                "USD 50 for credit cards and up to USD 500 for delayed debit card loss notifications where "
                "gross negligence is not present. Authorized push-payment scams are evaluated case-by-case "
                "under the vulnerability review rubric."
            ),
        },
        {
            "doc_id": "POL-UND-001",
            "title": "Personal Loan Eligibility & Underwriting Criteria",
            "category": "underwriting",
            "effective_date": "2026-01-05",
            "version": "3.1",
            "content": (
                "Standard unsecured personal loan eligibility requires a minimum verified annual income of "
                "USD 24,000, a debt-to-income (DTI) ratio at or below 43% for streamlined underwriting review, "
                "and loan tenure between 12 and 84 months. Applications with DTI between 43% and 50% are not "
                "automatically rejected; instead they require manual senior underwriter review examining liquid "
                "reserves and repayment history. Applicants with repayment history score below 0.55 require "
                "documented mitigating factors before approval."
            ),
        },
        {
            "doc_id": "POL-UND-002",
            "title": "Credit Risk Probability Bands & Review Recommendations",
            "category": "underwriting",
            "effective_date": "2026-02-28",
            "version": "2.0",
            "content": (
                "Estimated loan default probabilities support underwriting triage only. LOW RISK (default "
                "probability below 0.35) maps to STANDARD_REVIEW_APPROVE_ELIGIBLE for expedited analyst sign-off. "
                "MODERATE RISK (0.35 to 0.59) maps to ENHANCED_MANUAL_REVIEW requiring income verification "
                "and secondary DTI stress testing. HIGH RISK (0.60 or above) maps to SENIOR_UNDERWRITER_REVIEW "
                "to evaluate collateral, reduced loan amount, shorter tenure, or structured decline with "
                "documented adverse action reasons. The platform never auto-rejects any loan application."
            ),
        },
        {
            "doc_id": "POL-UND-003",
            "title": "Adverse Action Notice & Explainability Requirements",
            "category": "underwriting",
            "effective_date": "2026-03-10",
            "version": "1.7",
            "content": (
                "If a human underwriter declines or counters a loan application, the applicant must receive a "
                "written Adverse Action Notice within 30 days detailing up to four primary specific reasons "
                "(such as elevated debt-to-income ratio, insufficient repayment history, or loan-to-income "
                "burden). Generic explanations such as 'failed AI score' are strictly prohibited. Protected "
                "attributes and synthetic audit group identifiers must never be used as underwriting features "
                "or cited as adverse action reasons."
            ),
        },
        {
            "doc_id": "POL-CLM-001",
            "title": "Payment & Card Claims Filing FAQs",
            "category": "claims_faq",
            "effective_date": "2026-01-30",
            "version": "1.9",
            "content": (
                "Frequently asked questions for banking claims: Customers can submit a claim through the mobile "
                "app, secure web portal, or 24/7 phone desk using their claim reference number. Required "
                "supporting documents include the transaction ID, date, merchant name, amount, and a brief "
                "narrative describing why the charge is disputed. Duplicate ATM cash-dispense claims require "
                "terminal reconciliation, which is typically completed within 5 to 7 business days. Claim status "
                "updates are issued via email or SMS every 10 business days until closure."
            ),
        },
        {
            "doc_id": "POL-CLM-002",
            "title": "Claims Escalation & Ombudsman Appeals FAQ",
            "category": "claims_faq",
            "effective_date": "2026-03-12",
            "version": "1.2",
            "content": (
                "If a customer disagrees with a closed claim decision, they may submit a formal appeal within "
                "30 calendar days of receiving the written resolution letter. Internal appeals are reviewed by "
                "an independent Appeals Specialist who was not involved in the original decision, with a response "
                "issued within 15 business days. If the customer remains unsatisfied after final internal review, "
                "the bank provides contact details for the external Financial Ombudsman Service or relevant "
                "consumer protection agency."
            ),
        },
        {
            "doc_id": "POL-GOV-001",
            "title": "AI Risk Co-Pilot Governance, Fairness Auditing & Record Retention",
            "category": "governance",
            "effective_date": "2026-03-15",
            "version": "1.0",
            "content": (
                "This unified AI platform operates strictly in advisory human-in-the-loop mode using synthetic "
                "simulation data. Model outputs must be accompanied by explainable reason indicators or source "
                "document citations. Fairness audits comparing True Positive Rate (TPR) and False Positive Rate "
                "(FPR) across synthetic_group cohorts must be conducted before every prototype release and after "
                "threshold adjustments; absolute disparity gaps exceeding 0.10 require formal documentation, "
                "root-cause analysis, and mitigation tracking. All advisory audit_events records are retained "
                "for 7 years without storing raw personal identifiers."
            ),
        },
    ]


def save_policy_corpus(docs: list[dict[str, Any]], corpus_dir: Path = POLICY_CORPUS_DIR) -> None:
    """Write individual markdown policy files and a JSON index for easy inspection."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for doc in docs:
        md_path = corpus_dir / f"{doc['doc_id']}.md"
        md_text = (
            f"---\n"
            f"doc_id: {doc['doc_id']}\n"
            f"title: {doc['title']}\n"
            f"category: {doc['category']}\n"
            f"effective_date: {doc['effective_date']}\n"
            f"version: {doc['version']}\n"
            f"---\n\n"
            f"# {doc['title']}\n\n"
            f"{doc['content']}\n"
        )
        md_path.write_text(md_text, encoding="utf-8")

    (corpus_dir / "index.json").write_text(json.dumps(docs, indent=2), encoding="utf-8")


def generate_all_datasets(seed: int = RANDOM_SEED) -> dict[str, Any]:
    """Generate all synthetic datasets, persist CSVs, policy docs, and populate SQL DB."""
    ensure_directories()
    init_db()

    tx_df = generate_transactions(seed=seed)
    loans_df = generate_loan_applications(seed=seed + 1)
    policy_docs = get_policy_documents()
    policy_df = pd.DataFrame(policy_docs)

    # Save raw CSV copies
    tx_df.to_csv(RAW_DATA_DIR / "transactions.csv", index=False)
    loans_df.to_csv(RAW_DATA_DIR / "loan_applications.csv", index=False)
    policy_df.to_csv(RAW_DATA_DIR / "policy_documents.csv", index=False)
    save_policy_corpus(policy_docs)

    # Populate relational SQLite tables
    n_tx = write_dataframe(tx_df, "transactions")
    n_loans = write_dataframe(loans_df, "loan_applications")
    n_policies = write_dataframe(policy_df, "policy_documents")

    summary = {
        "transactions": n_tx,
        "fraud_rate": round(float(tx_df["fraud_label"].mean()), 4),
        "unique_customers": int(tx_df["customer_id"].nunique()),
        "loan_applications": n_loans,
        "default_rate": round(float(loans_df["default_label"].mean()), 4),
        "unique_applicants": int(loans_df["applicant_id"].nunique()),
        "audit_groups": loans_df[AUDIT_GROUP_COLUMN].value_counts().sort_index().to_dict(),
        "policy_documents": n_policies,
    }
    print("[data_generation] Completed:", json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    generate_all_datasets()
