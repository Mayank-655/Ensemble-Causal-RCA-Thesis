# Combined ensemble CV results (validation only) — n=451

**Date:** 2026-09-01  
**Pool:** RE1 validation (262) + RE2 validation (189) = **451** cases  
**Folds:** Fresh 5-fold CV on combined pool (`data/splits/combined_validation_folds.json`, seed 42)  
**Test set:** Combined test (194) **not touched**

Artifacts:
- `results/ensemble_cv_summary_combined.csv`
- `results/ensemble_search_log_combined.csv`
- `results/ensemble_conditional_weights_combined_allval.json`
- `results/ensemble_significance_combined.csv`

---

## Cross-validated holdout accuracy (mean ± std over 5 folds)

| Method | AC@1 | AC@3 | AC@5 |
|--------|------|------|------|
| **Fixed weights** | **0.084 ± 0.029** | 0.264 ± 0.028 | **0.410 ± 0.035** |
| Borda (rank avg) | 0.078 ± 0.029 | **0.268 ± 0.046** | 0.399 ± 0.025 |
| Conditional (Approach B) | 0.062 ± 0.026 | 0.215 ± 0.022 | 0.397 ± 0.030 |

**RE1-only comparison (n=262):** Conditional led AC@5 (0.447); fixed led AC@1. On the larger pool, **fixed now leads AC@5** and conditional drops to third.

---

## All-validation fit (inspection only — not CV, not test)

| Method | AC@1 | AC@3 | AC@5 | Avg@5 |
|--------|------|------|------|-------|
| Conditional | 0.082 | 0.282 | **0.441** | **0.272** |
| Fixed | **0.084** | **0.277** | 0.432 | 0.259 |
| Borda | 0.078 | 0.268 | 0.399 | 0.242 |

### Conditional weights (all 451 validation cases, fit objective = Avg@5)

| Fault | PC | LiNGAM | Granger |
|-------|-----|--------|---------|
| cpu | 0.747 | 0.213 | 0.040 |
| delay | 0.017 | **0.902** | 0.082 |
| disk | 0.077 | 0.659 | 0.265 |
| loss | 0.231 | **0.714** | 0.056 |
| mem | **0.975** | 0.005 | 0.019 |
| socket | 0.002 | **0.980** | 0.018 |

Fixed (all cases): PC=0.071, LiNGAM=0.892, Granger=0.037

---

## Paired significance (OOF, n=451)

| Comparison | Metric | mean diff | Wilcoxon p | Significant? |
|------------|--------|-----------|------------|--------------|
| Conditional vs Fixed | AC@1 | -0.022 | 0.077 | No |
| Conditional vs Borda | AC@1 | -0.016 | 0.274 | No |
| Conditional vs Fixed | AC@3 | -0.049 | **0.014** | **Yes** |
| Conditional vs Borda | AC@3 | -0.053 | **0.010** | **Yes** |
| Conditional vs Fixed | AC@5 | -0.013 | 0.527 | No |
| Conditional vs Borda | AC@5 | -0.002 | 0.922 | No |

At n=451, conditional is **significantly worse** than fixed/Borda at AC@3, but **not** at AC@5. No method significantly beats fixed at AC@5.

---

## Reading notes

- Expanding the pool changed the ranking: RE2 cases (especially TT) shift ensemble weight search toward LiNGAM-heavy fixed weights.
- Conditional overfits fault-specific weights on sparse strata (e.g. socket n=32 in val) and loses CV stability.
- **Recommendation pending:** Fixed weights look strongest on combined CV AC@5; confirm before final test evaluation on 194 locked cases.
