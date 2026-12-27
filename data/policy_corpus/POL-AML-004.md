---
doc_id: POL-AML-004
title: Sanctions Screening & Watchlist Match Resolution
category: aml_fraud
effective_date: 2026-02-20
version: 2.0
---

# Sanctions Screening & Watchlist Match Resolution

All wire transfers and new onboarding records are screened against fictionalized consolidated sanctions watchlists in this prototype environment. Potential fuzzy-name matches above 0.85 similarity are routed to a specialist analyst queue for secondary identifier comparison (date of birth, nationality, and document ID). False positives must be documented with written rationale and retained in the audit log for 7 years. Confirmed matches escalate immediately to the Chief Compliance Officer.
