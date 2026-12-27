# Dataset Dictionary (100% Synthetic Prototype Data)

> **Governance Notice:** All records in `data/banking_risk.db` and `data/raw/*.csv` are synthetically generated using NumPy with fixed seeds (`RANDOM_SEED=42`). No real PII, customer names, SSNs, card numbers, or live banking feeds are used.

---

## 1. Table: `transactions` (20,000 rows)

Used for fraud detection training and chronological evaluation (80% earliest train / 20% latest held-out test).

| Column | Type | Constraints / Domain | Description | Leakage Rule |
| :--- | :--- | :--- | :--- | :--- |
| `transaction_id` | `TEXT` (PK) | `TX-000001` .. `TX-020000` | Unique synthetic transaction ID | Excluded from features |
| `customer_id` | `TEXT` | `CUST-00001` .. `CUST-02500` | Synthetic customer identifier | Grouping key only |
| `timestamp` | `TEXT` | ISO-8601 UTC (2026-01 to 2026-06) | Event timestamp | Used for temporal split & cyclical hour features |
| `amount` | `REAL` | `>= 1.50`, `<= 25,000.00` | Transaction amount (USD) | Model feature (+ `log_amount`) |
| `channel` | `TEXT` | `online \| pos \| atm \| wire \| mobile` | Payment channel | One-hot encoded feature |
| `merchant_category` | `TEXT` | `grocery \| retail \| travel \| crypto \| electronics \| dining \| utility \| gaming` | Merchant sector | One-hot encoded feature |
| `location_change` | `INTEGER` | `0` or `1` | Binary flag for abrupt location change vs. baseline | Model feature |
| `prior_count` | `INTEGER` | `>= 0` | Count of strictly earlier transactions for same `customer_id` | Causal feature (zero future leakage) |
| `fraud_label` | `INTEGER` | `0` (legit), `1` (fraud) | Synthetic binary target (~4–5% positive rate) | Target only |

---

## 2. Table: `loan_applications` (5,000 rows)

Used for credit default estimation (stratified 80/20 applicant split) and separate post-hoc fairness auditing.

| Column | Type | Constraints / Domain | Description | Leakage / Fairness Rule |
| :--- | :--- | :--- | :--- | :--- |
| `applicant_id` | `TEXT` (PK) | `APP-00001` .. `APP-05000` | Unique synthetic applicant identifier | Stratified split key; excluded from features |
| `income` | `REAL` | `18,000` – `350,000` USD | Annual gross income | Model feature |
| `debt` | `REAL` | `>= 0` USD | Total existing debt | Model feature (+ `dti_ratio`) |
| `loan_amount` | `REAL` | `2,500` – `250,000` USD | Requested loan principal | Model feature (+ `lti_ratio`) |
| `tenure` | `INTEGER` | `12, 24, 36, 48, 60, 72, 84` months | Loan duration in months | Model feature |
| `repayment_history` | `REAL` | `0.05` – `1.00` | Normalized historical repayment reliability | Model feature |
| `default_label` | `INTEGER` | `0` (repaid), `1` (default) | Synthetic binary default outcome | Target only |
| `synthetic_group` | `TEXT` | `Group_A \| Group_B \| Group_C \| Group_D` | Fictional audit cohort | **STRICTLY EXCLUDED from model training; audit only** |

---

## 3. Table: `policy_documents` (16 rows)

Fictional banking policy corpus indexed for grounded RAG retrieval.

| Column | Type | Description |
| :--- | :--- | :--- |
| `doc_id` | `TEXT` (PK) | Exact citation key (e.g., `POL-KYC-001`, `POL-AML-002`, `POL-UND-001`) |
| `title` | `TEXT` | Policy document title |
| `category` | `TEXT` | `kyc \| aml_fraud \| dispute \| underwriting \| claims_faq \| governance` |
| `effective_date` | `TEXT` | `YYYY-MM-DD` effective date |
| `version` | `TEXT` | Document revision string |
| `content` | `TEXT` | Authoritative fictional policy text |

---

## 4. Table: `audit_events` (runtime log)

Append-only PII-free advisory audit trail written by FastAPI and Gradio.

| Column | Type | Description |
| :--- | :--- | :--- |
| `event_id` | `TEXT` (PK) | Unique `AUD-XXXXXXXXXXXX` identifier |
| `timestamp` | `TEXT` | ISO-8601 UTC timestamp |
| `endpoint` | `TEXT` | `/predict/fraud`, `/predict/credit`, `/ask`, or `gradio:*` |
| `event_type` | `TEXT` | `fraud_screen`, `credit_review`, or `policy_query` |
| `model_name` | `TEXT` | Model or retriever backend used |
| `model_version` | `TEXT` | Service/model version |
| `input_reference_id` | `TEXT` | Synthetic ID or non-PII reference |
| `risk_or_confidence` | `REAL` | Fraud score, default probability, or RAG confidence |
| `advisory_outcome` | `TEXT` | Advisory band/recommendation/status |
| `human_review_required` | `INTEGER` | Always `1` (CHECK constraint enforced) |
| `metadata_json` | `TEXT` | Structured non-PII summary metadata |

---

## 5. Tableau Export Datasets (`data/tableau/*.csv`)

| File | Grain | Dashboard Use |
| :--- | :--- | :--- |
| `alert_volumes.csv` | Date × Channel × Alert Band | Daily alert triage volume & dollar exposure |
| `risk_distributions.csv` | Task × Score Bin (0.0–1.0 deciles) | Score histograms & positive-rate separation |
| `fraud_model_comparison.csv` | Fraud Model | Precision, Recall, F1, PR-AUC, ROC-AUC, confusion matrix |
| `credit_model_comparison.csv` | Credit Model | ROC-AUC, Brier Score, thresholded confusion matrix |
| `credit_calibration_bins.csv` | Credit Model × Quantile Bin | Reliability / calibration curve |
| `fairness_audit_metrics.csv` | Synthetic Cohort | TPR, FPR, selection rate, and overall disparity gaps |
