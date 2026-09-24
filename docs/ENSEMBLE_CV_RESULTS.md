# Ensemble CV results (validation only) — pending confirmation

**Date:** 2026-08-20  
**Status:** Exploratory / awaiting confirmation before finalizing the ensemble rule  
**Test set:** not touched

## Method (Approach B)

Single **fault-conditional softmax** weight model:
- Input: fault type ∈ {cpu, delay, disk, loss, mem}
- Output: weights (PC, LiNGAM, Granger) summing to 1
- Fit **jointly** on all training cases in a fold (one objective over all faults — not five independent searches)
- Combination rule: weighted reciprocal-rank scoring of the three service rankings

Comparisons on the **same** `validation_folds.json` (5-fold, seed 42):
- **fixed:** one shared weight triple for all cases
- **borda:** equal rank averaging (ablation)

Artifacts:
- `results/ensemble_search_log.csv` — every fold / method / train+holdout row
- `results/ensemble_cv_summary.csv` — mean±std over folds
- `results/ensemble_conditional_weights_allval.json` — all-val fit for sanity check

---

## Cross-validated holdout accuracy (mean ± std over 5 folds)

| Method | AC@1 | AC@3 | AC@5 |
|--------|------|------|------|
| **Conditional (Approach B)** | 0.084 ± 0.026 | 0.260 ± 0.008 | **0.447 ± 0.042** |
| Fixed weights | **0.099 ± 0.046** | 0.244 ± 0.021 | 0.412 ± 0.053 |
| Borda (rank avg) | 0.095 ± 0.026 | **0.282 ± 0.054** | 0.408 ± 0.053 |

### Does conditioning earn its complexity?

On this CV setup:
- Conditional is **best on AC@5**, and most stable on AC@3 (lowest std).
- Fixed and Borda are **competitive / slightly better on AC@1**; Borda leads AC@3.
- Conditioning is **not** a clear win across all k — worth confirming whether to keep Approach B, prefer fixed, or use Borda as primary ablation with conditional as optional.

---

## Sanity-check weights (fit on all 262 validation cases)

| Fault | PC | LiNGAM | Granger | Expected from baseline table? |
|-------|-----|--------|---------|-------------------------------|
| cpu | **0.85** | 0.04 | 0.11 | PC strong on several systems — plausible |
| delay | 0.05 | **0.88** | 0.07 | **Yes — LiNGAM favored for delay** |
| disk | **0.60** | 0.34 | 0.06 | **Yes — PC favored for disk** |
| loss | 0.07 | **0.89** | 0.04 | LiNGAM-heavy (baseline was mixed) |
| mem | **0.97** | 0.01 | 0.02 | PC-heavy |

Fixed all-val weights: PC=0.11, **LiNGAM=0.78**, Granger=0.11.

In-sample (all-val, optimistic — not CV):
| Method | AC@1 | AC@3 | AC@5 |
|--------|------|------|------|
| Conditional | 0.103 | 0.324 | 0.473 |
| Fixed | 0.099 | 0.275 | 0.443 |
| Borda | 0.095 | 0.282 | 0.408 |

---

**Awaiting confirmation** before locking the ensemble design for the thesis / test evaluation.

---

## Fit objective (clarification)

Both the CV fits and the all-262 “sanity-check weights” maximize **Avg@5** on the training cases:

\[
\mathrm{Avg@5} = \frac{1}{5}\sum_{k=1}^{5}\mathrm{hit@}k
\]

This is **not** AC@1, AC@3, or AC@5 alone. See `src/ensemble/weights.py` (`_eval_avg5`).

### Why LiNGAM can get ~0.89 weight on `loss` even if PC leads standalone AC@5

From validation baselines on **loss** (Table in `docs/BASELINE_RESULTS.md`):

| Algo | AC@1 | AC@3 | AC@5 |
|------|------|------|------|
| PC | 0.075 | 0.283 | **0.509** |
| LiNGAM | **0.094** | **0.321** | 0.472 |

PC is only ahead at AC@5. LiNGAM is ahead at AC@1 and AC@3. Because Avg@5 averages hit@1…hit@5, early-rank hits are rewarded repeatedly, so the optimizer can prefer LiNGAM even when PC wins raw AC@5. Ensemble weights also optimize the **fused** reciprocal-rank ranking, not “pick the single best baseline column.”

---

## Paired significance (OOF validation, n=262)

Per-case out-of-fold hits: fit Cond/Fixed on each train fold, score holdout cases, concatenate. Tests: Wilcoxon signed-rank, paired t-test, McNemar (binary). Full table: `results/ensemble_significance.csv`.

| Metric | Comparison | Δ (Cond − other) | Wilcoxon p | paired t p | McNemar p |
|--------|------------|------------------|------------|------------|-----------|
| AC@1 | Cond vs Fixed | −0.015 | 0.39 | 0.39 | 0.52 |
| AC@1 | Cond vs Borda | −0.011 | 0.58 | 0.58 | 0.71 |
| AC@3 | Cond vs Fixed | +0.015 | 0.54 | 0.54 | 0.64 |
| AC@3 | Cond vs Borda | −0.023 | 0.41 | 0.41 | 0.49 |
| AC@5 | Cond vs Fixed | +0.034 | 0.17 | 0.17 | 0.22 |
| AC@5 | Cond vs Borda | +0.038 | 0.21 | 0.21 | 0.26 |

**Reading:** no comparison reaches p &lt; 0.05. Differences are **within noise** at conventional significance levels; AC@5’s Cond edge is the strongest numerically but still not significant here.
