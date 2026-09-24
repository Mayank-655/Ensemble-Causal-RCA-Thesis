# Thesis repository guide (professor / reviewer)

**Project:** Ensemble causal discovery for microservice root-cause analysis (RCAEval RE1 + RE2)  
**Repository:** [Ensemble-Causal-RCA-Thesis](https://github.com/Mayank-655/Ensemble-Causal-RCA-Thesis)  
**Last updated:** 2026-09-24

This repo is a **thesis fork** of [RCAEval](https://github.com/phamquiluan/RCAEval). It contains the **experiment code**, **locked protocol**, **full result artifacts**, and **written reports**. The **thesis PDF/manuscript** is maintained separately by the student; this repo is the reproducible evidence trail.

---

## 1. Where is the thesis?

| Item | Location |
|------|----------|
| Written thesis document | **Not in this repo** — submit/share via university / separate document store |
| Experiment narrative & tables | `docs/` (see section 3 below) |
| **Code ↔ thesis chapters (Ch. 5–6)** | [`docs/THESIS_CODE_REFERENCE.md`](THESIS_CODE_REFERENCE.md) |
| Locked design & decisions | [`docs/DECISIONS.md`](DECISIONS.md) |
| Advisor formalization (methods + stats) | [`docs/ADVISOR_GROUP_B_C.md`](ADVISOR_GROUP_B_C.md) |
| High-level progress | [`docs/STATUS.md`](STATUS.md) |

---

## 2. Where is the dataset?

| Item | Location |
|------|----------|
| **Raw telemetry (RE1, RE2)** | **Not in Git** (too large; gitignored). Download via upstream RCAEval — see [`docs/SETUP.md`](SETUP.md) and [`README.md`](../README.md) |
| Expected layout after download | `data/RE1/`, `data/RE2/` |
| **Train/validation/test splits (tracked)** | `data/splits/` — RE1 frozen splits, RE2 splits, combined 451-val / 194-test pools, CV fold JSON |
| Case export for plotting (example) | `results/exports/RE1-SS__carts_mem__2_telemetry.csv` |

**RE1:** 375 cases (OB + SS + TT), 5 fault types.  
**RE2:** 270 cases, 6 fault types (adds `socket`).  
**Combined evaluation:** 451 validation + 194 test (see `data/splits/combined_split_manifest.json`).

---

## 3. What problems were solved? (results map)

### Problem A — Reproducible baselines on service-level metrics

- **Code:** `src/algorithms/` (PC, DirectLiNGAM, Granger + PageRank ranking)
- **Runner:** `scripts/run_baselines.py` (RE1 + RE2, resumable JSON checkpoints)
- **Raw outputs:** `results/raw/` (one JSON per case × algorithm; RE1 + RE2 complete)
- **Reports:** [`docs/BASELINE_RESULTS.md`](BASELINE_RESULTS.md) (RE1 val), [`docs/RE2_BASELINE_RESULTS.md`](RE2_BASELINE_RESULTS.md) (RE2 val)

### Problem B — Ensemble design & cross-validation

- **Code:** `src/ensemble/` (fixed weights, fault-conditional softmax, Borda)
- **CV:** `scripts/run_ensemble_cv.py`, `scripts/run_ensemble_significance.py`
- **RE1-only CV (n=262):** [`docs/ENSEMBLE_CV_RESULTS.md`](ENSEMBLE_CV_RESULTS.md)
- **Combined CV (n=451):** [`docs/ENSEMBLE_CV_RESULTS_COMBINED.md`](ENSEMBLE_CV_RESULTS_COMBINED.md)
- **Socket ablation:** `results/ensemble_cv_socket_ablation.json`, `scripts/analyze_socket_cv_ablation.py`

### Problem C — Primary method locked & final test (single shot)

- **Decision:** Fixed-weight ensemble primary ([`docs/DECISIONS.md`](DECISIONS.md), 2026-09-01)
- **Final test (n=194):** [`docs/ENSEMBLE_TEST_RESULTS.md`](ENSEMBLE_TEST_RESULTS.md)
- **Script:** `scripts/run_ensemble_test.py`
- **Artifacts:** `results/ensemble_test_*.csv/json`

### Problem D — Statistical rigor & formalization (advisor feedback)

- **Extract:** [`docs/ADVISOR_GROUP_B_C.md`](ADVISOR_GROUP_B_C.md)
- **Supporting log:** `results/_advisor_c1_c2.txt`

---

## 4. Repository layout (quick)

```
docs/           Thesis-facing reports and locked decisions
data/splits/    All split IDs and CV folds (no raw CSV telemetry)
src/
  preprocessing/  RE1/RE2 loading, service-level aggregation, splits
  algorithms/     PC, LiNGAM, Granger baselines
  ensemble/       Weighted voting + Borda
  evaluation/     AC@k / Avg@k metrics
scripts/        Runnable experiment drivers
results/
  raw/            Per-case baseline JSON (full sweep)
  exports/        Small CSV extracts for figures
  ensemble_*      CV, test, significance tables
```

---

## 5. How to reproduce (minimal)

1. Clone this repo; install deps per `docs/SETUP.md`.
2. Download RE1/RE2 into `data/RE1`, `data/RE2` (not versioned here).
3. Splits already in `data/splits/` — no need to reshuffle RE1 test.
4. Re-run baselines: `python scripts/run_baselines.py --dataset re2` (etc.) — skips existing `results/raw/` files.
5. Ensemble CV: `python scripts/run_ensemble_cv.py` (combined folds by default).
6. **Do not re-run** final test unless intentionally repeating the locked evaluation.

---

## 6. Contact

Student repository owner: see GitHub `Mayank-655/Ensemble-Causal-RCA-Thesis`.
