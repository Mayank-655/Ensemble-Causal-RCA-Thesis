# Baseline run completion log

**Status:** COMPLETE  
**Recorded:** 2026-07-29  
**Job:** Full RE1 baseline comparison (PC vs LiNGAM vs Granger), service-level metrics  

---

## Completion evidence

| Check | Value |
|-------|-------|
| Cases complete | **375 / 375** |
| Partial cases | 0 |
| Raw result JSON files | **1125** (= 375 cases × 3 algorithms) |
| Progress log final lines | `END complete_cases=375/375` then `WATCHDOG DONE 375/375` |
| Final case | `RE1-TT/ts-travel-service_mem/5` (test split) |
| Final timestamp (UTC) | 2026-07-29T02:15:43Z |

## Experimental protocol (locked)

- Dataset: RCAEval RE1 (OB + SS + TT), service-level cpu/mem/latency
- Algorithms: `pc`, `lingam`, `granger`
- Split seed: **42** → validation **262**, test **113**
- Window: RCAEval harness (`length=20` → 600 rows/side)
- Checkpoint dir: `results/raw/`
- Live progress archive: `results/progress.log` (also copied below)

## Where outputs are saved

| Path | Contents |
|------|----------|
| `results/raw/*.json` | Per-case algorithm outputs (ranked services, hits, runtime, split tag) |
| `results/progress.log` | Full chronological run log (skips, resumes, watchdog) |
| `results/logs/progress_log_copy.txt` | Snapshot copy of progress.log at completion |
| `results/logs/BASELINE_RUN_COMPLETE.md` | This file |
| `results/validation_summary/` | **Validation-only** comparison tables |
| `data/splits/` | validation/test IDs + 5 folds + manifest |

## Validation-only summary (test set NOT analyzed)

Overall on validation (n=262):

| Algorithm | AC@1 | AC@3 | AC@5 | Avg@5 | mean runtime (s) |
|-----------|------|------|------|-------|------------------|
| PC | 0.073 | 0.244 | 0.454 | 0.256 | 48.2 |
| LiNGAM | 0.099 | 0.290 | 0.427 | 0.269 | 83.8 |
| Granger | 0.053 | 0.191 | 0.389 | 0.213 | 20.8 |

**Confirmation:** Test-set results were saved to `results/raw/` with `split="test"` but were **not** aggregated into accuracy tables. They remain reserved for the final ensemble evaluation.

## Next thesis step

Ensemble weight search via 5-fold CV on the **validation** set only (`data/splits/validation_folds.json`), then a single locked test evaluation.
