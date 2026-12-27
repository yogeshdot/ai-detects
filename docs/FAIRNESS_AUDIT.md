# Fairness Audit Report — Synthetic Credit Risk Evaluation

> **ADVISORY NOTICE:** This audit uses 100% synthetic `synthetic_group` labels strictly for prototype evaluation. It does **not** certify regulatory compliance, non-discrimination, or production readiness.

- **Model Audited:** `xgboost`
- **Audit Column (excluded from training):** `synthetic_group`
- **Selected Probability Threshold:** `0.35`
- **Governance Gap Threshold (`POL-GOV-001`):** `0.1`

## Disparity Gap Summary

| Metric | Max - Min Gap | Exceeds 0.10 Threshold? |
| :--- | ---: | :--- |
| True Positive Rate (TPR) Gap | 0.0700 | No |
| False Positive Rate (FPR) Gap | 0.0919 | No |
| Selection Rate Gap | 0.0885 | Info |

## Group-Level Metrics

| Cohort | Count | Base Default Rate | Mean Pred Prob | Selection Rate | TPR | FPR | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Group_A | 413 | 0.1913 | 0.2089 | 0.2010 | 0.6582 | 0.0928 | 0.8849 |
| Group_B | 269 | 0.2528 | 0.2352 | 0.2119 | 0.5882 | 0.0846 | 0.8242 |
| Group_C | 204 | 0.2843 | 0.2690 | 0.2696 | 0.6552 | 0.1164 | 0.8470 |
| Group_D | 114 | 0.2544 | 0.2772 | 0.2895 | 0.6207 | 0.1765 | 0.7858 |

## Interpretation & Recommended Mitigations

1. **Fairness through unawareness is insufficient alone:** Although `synthetic_group` was strictly stripped prior to model fitting, correlated structural features (`income`, `repayment_history`, `dti_ratio`) and simulated base-rate offsets produce observable cohort differences.
2. **Human-in-the-loop safeguard:** Elevated-risk flags trigger `ENHANCED_MANUAL_REVIEW` or `SENIOR_UNDERWRITER_REVIEW` — never automatic rejection.
3. **Potential mitigations for real deployments:** Group-aware calibration diagnostics, feature auditing for undue proxy risk, regular disparate-impact testing with legal counsel, and structured appeal paths (`POL-UND-003`).

## Limitations

- All cohorts (`synthetic_group`) are fictional and synthetically generated; results do NOT imply fairness or compliance for real protected classes.
- Excluding `synthetic_group` from training removes direct group usage (fairness through unawareness) but does not eliminate indirect proxy correlation via income, debt-to-income, or repayment history.
- Subgroup sample sizes on the 20% held-out split introduce sampling variance in TPR/FPR estimates.
- Equalizing TPR and FPR simultaneously across groups with differing base rates is mathematically impossible (impossibility theorem of fairness metrics).
- Mitigation requires human underwriting oversight, periodic threshold calibration reviews, and formal legal/compliance governance outside this prototype.
