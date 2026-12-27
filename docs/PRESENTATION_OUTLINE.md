# Final Presentation Outline — Unified AI Banking Risk & Policy Co-Pilot

1. **Title & Scope:** Industry simulation prototype for human-in-the-loop analyst decision support (100% synthetic data, zero auto-blocking / zero auto-rejection).
2. **Problem Statement & Business Objectives:** Reduce manual triage fatigue, prioritize high-risk fraud alerts, support consistent underwriting reviews, and deliver cited policy answers without hallucination.
3. **System Architecture:** Four-layer design — SQL Data Layer → Predictive ML Layer (LR / XGBoost / NN) → Grounded RAG Layer → FastAPI / Gradio / Tableau / Docker / AWS.
4. **Data Governance & Zero Label Leakage:**
   - 20k transactions (`prior_count` strictly causal per customer, chronological 80/20 split).
   - 5k loan applications (stratified applicant split; `synthetic_group` excluded from training).
   - 16 fictional policy docs + PII-free `audit_events` trail.
5. **Fraud Detection Results:** Precision, Recall, F1, PR-AUC, Confusion Matrix comparison (LR baseline vs. XGBoost vs. Neural Network) + alert band triage (`LOW` / `MEDIUM` / `HIGH`).
6. **Credit Risk Results & Calibration:** ROC-AUC, Brier Score, 10-bin calibration curve, and thresholded review recommendations.
7. **Fairness Audit & Limitations:** TPR/FPR across `Group_A`–`Group_D`, disparity gap table, proxy-correlation note, and mitigation roadmap.
8. **Policy Assistant (RAG) Benchmark:** 24-question evaluation (16 in-scope + 8 out-of-scope), grounded citation rate, and explicit `insufficient_evidence` guardrails.
9. **Live Demo Flow:** FastAPI Swagger (`/docs`) → Gradio multi-tab UI → Tableau dashboard CSVs → MLflow/W&B local run logs.
10. **Deployment, Security & Responsible AI:** Hardened non-root Dockerfile, least-privilege AWS S3/EC2 guide, teardown checklist, and explicit disclaimer against claiming production readiness or regulatory compliance.
