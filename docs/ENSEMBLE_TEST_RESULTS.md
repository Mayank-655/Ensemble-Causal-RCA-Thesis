# Final locked ensemble test results — n=194

**Date:** 2026-09-01  
**Pool:** RE1 test (113) + RE2 test (81) = **194** cases  
**Weight fitting:** All **451** combined validation cases (seed=42)  
**Primary method (pre-registered):** Fixed-weight ensemble  
**Comparison methods:** Conditional (Approach B), Borda rank-averaging  

This is the single final test evaluation. No further model changes.

Artifacts:
- `results/ensemble_test_summary.csv`
- `results/ensemble_test_significance.csv`
- `results/ensemble_test_weights.json`
- `results/ensemble_test_per_case.json`

---

## Test accuracy (all three methods)

| Method | AC@1 | AC@3 | AC@5 | Avg@5 |
|--------|------|------|------|-------|
| **Fixed (primary)** | 0.077 | 0.273 | 0.464 | 0.270 |
| Conditional | 0.077 | **0.314** | **0.521** | **0.305** |
| Borda | **0.129** | **0.314** | 0.500 | 0.312 |

**Validation CV vs test:** On combined validation CV (n=451), fixed led AC@5 (0.410). On test, conditional leads AC@5 (0.521) with fixed at 0.464 — a reversal that does not reach significance (see below). Borda leads AC@1 on test.

---

## Fitted weights (validation fit, applied to test)

**Fixed:** PC=0.071, LiNGAM=0.892, Granger=0.037

**Conditional (per fault):**

| Fault | PC | LiNGAM | Granger |
|-------|-----|--------|---------|
| cpu | 0.747 | 0.213 | 0.040 |
| delay | 0.017 | 0.902 | 0.082 |
| disk | 0.077 | 0.659 | 0.265 |
| loss | 0.231 | 0.714 | 0.056 |
| mem | 0.975 | 0.005 | 0.019 |
| socket | 0.002 | 0.980 | 0.018 |

---

## Paired significance (test set, n=194)

| Comparison | Metric | mean diff (a−b) | Wilcoxon p | Significant? |
|------------|--------|-----------------|------------|--------------|
| Conditional vs Fixed | AC@1 | 0.000 | 1.000 | No |
| Conditional vs Borda | AC@1 | −0.052 | 0.059 | No |
| **Fixed vs Borda** | **AC@1** | **−0.052** | **0.041** | **Yes** |
| Conditional vs Fixed | AC@3 | +0.041 | 0.117 | No |
| Conditional vs Borda | AC@3 | 0.000 | 1.000 | No |
| Fixed vs Borda | AC@3 | −0.041 | 0.228 | No |
| Conditional vs Fixed | AC@5 | +0.057 | 0.063 | No |
| Conditional vs Borda | AC@5 | +0.021 | 0.564 | No |
| Fixed vs Borda | AC@5 | −0.036 | 0.317 | No |

At α=0.05, the only significant difference is **Borda beating fixed at AC@1**. No method significantly beats another at AC@3 or AC@5.

---

## Reading notes

- **Primary method rationale stands on validation:** Fixed was designated primary based on combined validation CV (strongest AC@5, confirmed by socket ablation). Test results are reported for transparency per the pre-registered plan.
- **Test reversal:** Conditional's test AC@5 (0.521) exceeds fixed (0.464), but the paired difference is not significant (p=0.063). This is consistent with modest sample size and the known validation→test ranking flip when pooling RE2.
- **Borda at AC@1:** Borda's significant AC@1 advantage over fixed does not translate to AC@5 on test.
- **Next step (out of scope here):** RE3 robustness check remains a separate evaluation.
