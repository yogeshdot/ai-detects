---
doc_id: POL-AML-002
title: Transaction Fraud Alert Bands & Human-in-the-Loop Triage
category: aml_fraud
effective_date: 2026-02-15
version: 2.4
---

# Transaction Fraud Alert Bands & Human-in-the-Loop Triage

Fraud model scores are mapped into three advisory alert bands. LOW (score below 0.30) indicates standard processing with passive audit logging. MEDIUM (score from 0.30 to 0.69) triggers analyst queue review and optional step-up customer confirmation such as one-time passcode verification. HIGH (score 0.70 or above) requires urgent manual analyst review within 15 minutes for wire or crypto-related transactions and 2 hours for card-not-present alerts. Under governance policy, the AI co-pilot must not automatically block payments without analyst authorization.
