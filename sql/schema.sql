-- =============================================================================
-- Unified AI Banking Risk & Policy Co-Pilot (Industry Simulation / Prototype)
-- Relational SQL Schema (SQLite-compatible, ANSI SQL portable to PostgreSQL)
-- STRICT GOVERNANCE: 100% synthetic data only. Zero real PII.
-- =============================================================================

PRAGMA foreign_keys = ON;

-- 1. Synthetic Transaction Records (Fraud Detection)
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id     TEXT PRIMARY KEY,
    customer_id        TEXT NOT NULL,
    timestamp          TEXT NOT NULL,            -- ISO-8601 UTC timestamp
    amount             REAL NOT NULL CHECK (amount >= 0),
    channel            TEXT NOT NULL,            -- online | pos | atm | wire | mobile
    merchant_category  TEXT NOT NULL,            -- grocery | retail | travel | crypto | electronics | dining | utility | gaming
    location_change    INTEGER NOT NULL CHECK (location_change IN (0, 1)),
    prior_count        INTEGER NOT NULL CHECK (prior_count >= 0),  -- strictly causal: earlier events for same customer
    fraud_label        INTEGER NOT NULL CHECK (fraud_label IN (0, 1))
);

CREATE INDEX IF NOT EXISTS idx_tx_customer_ts ON transactions (customer_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_tx_timestamp   ON transactions (timestamp);

-- 2. Synthetic Loan Applications (Credit Risk & Post-Hoc Fairness Audit)
CREATE TABLE IF NOT EXISTS loan_applications (
    applicant_id       TEXT PRIMARY KEY,
    income             REAL NOT NULL CHECK (income > 0),
    debt               REAL NOT NULL CHECK (debt >= 0),
    loan_amount        REAL NOT NULL CHECK (loan_amount > 0),
    tenure             INTEGER NOT NULL CHECK (tenure > 0),  -- months
    repayment_history  REAL NOT NULL CHECK (repayment_history BETWEEN 0.0 AND 1.0),
    default_label      INTEGER NOT NULL CHECK (default_label IN (0, 1)),
    -- Governance: strictly excluded from model training features; audit use only
    synthetic_group    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_loan_group ON loan_applications (synthetic_group);

-- 3. Banking Policy Corpus (Grounded RAG Knowledge Base)
CREATE TABLE IF NOT EXISTS policy_documents (
    doc_id             TEXT PRIMARY KEY,
    title              TEXT NOT NULL,
    category           TEXT NOT NULL,            -- kyc | aml_fraud | dispute | underwriting | claims_faq | governance
    effective_date     TEXT NOT NULL,            -- YYYY-MM-DD
    version            TEXT NOT NULL DEFAULT '1.0',
    content            TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_policy_category ON policy_documents (category);

-- 4. Advisory Audit Trail (Human-in-the-Loop Governance Log)
CREATE TABLE IF NOT EXISTS audit_events (
    event_id               TEXT PRIMARY KEY,
    timestamp              TEXT NOT NULL,        -- ISO-8601 UTC timestamp
    endpoint               TEXT NOT NULL,        -- /predict/fraud | /predict/credit | /ask
    event_type             TEXT NOT NULL,        -- fraud_screen | credit_review | policy_query
    model_name             TEXT,
    model_version          TEXT,
    input_reference_id     TEXT,                 -- synthetic tx/applicant ID or anonymized hash (never PII)
    risk_or_confidence     REAL,
    advisory_outcome       TEXT NOT NULL,        -- e.g. HIGH_ALERT | REVIEW | GROUNDED | INSUFFICIENT_EVIDENCE
    human_review_required  INTEGER NOT NULL DEFAULT 1 CHECK (human_review_required = 1),
    metadata_json          TEXT                  -- structured JSON summary (no PII)
);

CREATE INDEX IF NOT EXISTS idx_audit_ts       ON audit_events (timestamp);
CREATE INDEX IF NOT EXISTS idx_audit_endpoint ON audit_events (endpoint);
