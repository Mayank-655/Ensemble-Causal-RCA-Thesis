# Locked Design Decisions

Updated as decisions are confirmed. Do not change silently.

## Dataset scope
- **Choice:** Full RE1 (all 3 systems: Online Boutique, Sock Shop, Train Ticket)
- **Rationale:** Metric-only, 375 failure cases; fits classical causal discovery methods
- **Data location:** `data/RE1/` (gitignored; downloaded via RCAEval utilities)

## Ensemble algorithms (baselines)
- **Choice:** PC, LiNGAM, Granger
- **Libraries:** `causal-learn` (and RCAEval wrappers / PyRCA where useful for algorithm code only)
- **Data:** RCAEval RE1 only — never PyRCA/CausalRCA sample data

## Metric granularity
- **Choice:** Service-level metrics only, on **all three** RE1 systems (OB + SS + TT)
- **Meaning:** Keep/aggregate to canonical per-service indicators (`cpu`, `mem`, `latency`), not raw Prometheus container series
- **Rejected alternative:** Train Ticket only with all raw metrics (too slow / weaker thesis story)

## Ensemble combination rule
- **Primary (locked 2026-09-01):** **Fixed-weight** softmax ensemble (no fault conditioning)
- **Comparison / ablation (reported alongside):** Fault-type-conditional weighted voting (Approach B) and Borda rank-averaging
- **Location:** `src/ensemble/`
- **CV (combined validation n=451):** See [`docs/ENSEMBLE_CV_RESULTS_COMBINED.md`](ENSEMBLE_CV_RESULTS_COMBINED.md)
- **Socket ablation (2026-09-01):** Excluding 32 RE2-only `socket` cases does not change the ranking; fixed still leads AC@5. Conditional's weakness is not socket-driven. Artifact: `results/ensemble_cv_socket_ablation.json`
- **Final test evaluation:** Single locked run on combined test n=194 — see [`docs/ENSEMBLE_TEST_RESULTS.md`](ENSEMBLE_TEST_RESULTS.md)

## Preprocessing parameters (configurable)
| Parameter | First-pass default | Notes |
|-----------|-------------------|--------|
| Resampling | Native RE1 granularity (no resample) | Observed ~**1 second** on RE1 OB/SS/TT samples |
| Window (RCAEval harness match) | `--length` **20** → **600 rows** each side of `inject_time` | Formula: `length * 60 // 2` (see `main.py`) |
| Wall-clock equivalent at 1s sampling | ~**10 minutes** pre-fault and ~10 minutes fault | Because native step is 1s, not 2s |

### Evidence (repo + Phase 1 inspection)
In RCAEval `main.py`:
- `--length` defaults to `20`
- Pre-fault: `data[time < inject_time].tail(length * 60 // 2)` → 600 rows
- Fault: `data[time >= inject_time].head(length * 60 // 2)` → 600 rows

Phase 1 on downloaded RE1 found median time-delta ≈ **1.0s**. So the harness default is **600 seconds ≈ 10 min** of wall-clock data per side, even though the CLI flag is named in “minutes” with a `// 2` conversion that assumed 2s sampling.

**First-pass choice:** match RCAEval’s **row window** (600 points / side), not a literal 20-minute wall-clock cut.  
If you later want true 20-minute wall-clock windows, set `window_minutes=20` with `row_count_mode="wall_clock"` in `PreprocessConfig` (configurable; not silently swapped).

All of the above remain **constructor / config parameters**, never silent hardcodes in algorithm logic.

## Train / validation / test protocol
- **Status:** Created 2026-07-28 (did not previously exist)
- **Method:** `sklearn.model_selection.StratifiedShuffleSplit` on all 375 RE1 cases
- **Stratify key:** `system|fault` (joint stratification by system and fault type)
- **Seed:** `42` (fixed; see `src/preprocessing/splits.py` → `RANDOM_SEED`)
- **Fractions:** ~70% validation / ~30% test → **262** validation, **113** test
- **Files:**
  - `data/splits/validation_ids.txt`
  - `data/splits/test_ids.txt`
  - `data/splits/validation_folds.json` (5 stratified folds on validation only; for future ensemble weight CV — not used yet)
  - `data/splits/split_manifest.json` (counts and metadata)

### Counts (seed=42)
| Split | n | OB | SS | TT |
|-------|---|----|----|----|
| Validation | 262 | 87 | 88 | 87 |
| Test | 113 | 38 | 37 | 38 |

| Fault | Validation | Test |
|-------|------------|------|
| cpu | 53 | 22 |
| delay | 52 | 23 |
| disk | 52 | 23 |
| loss | 53 | 22 |
| mem | 52 | 23 |

### Validation folds (future ensemble weight search)
- **Method:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the validation IDs only
- **File:** `data/splits/validation_folds.json`
- **Rule:** Do **not** use these folds until after baseline review; test set remains locked until final evaluation

### Analysis rule
- Baseline comparison tables / tuning / ensemble weight search: **validation only**
- **Test set:** store raw per-case outputs only; no accuracy aggregation until final locked evaluation
- **Baseline tables (validation):** see [`docs/BASELINE_RESULTS.md`](BASELINE_RESULTS.md) and `results/validation_summary/` (`overall_by_algorithm.csv`, `by_system.csv`, `by_fault.csv`)

### 2026-08-16 — Test-case force re-run (smoke overlap precaution)
Three test-set case IDs overlapped with the earlier 6-case smoke test:
- `RE1-OB/adservice_cpu/2`
- `RE1-SS/carts_cpu/1`
- `RE1-TT/ts-auth-service_cpu/1`

They were **re-run with `--force`** using the identical official pipeline/config (`scripts/run_baselines.py`, service-level `PreprocessConfig`), overwriting their `results/raw/` JSON files.

**Why:** eliminate any residual concern about analyst-peeking bias from having viewed smoke-test output that included these cases.

**Context (no protocol change):**
- Smoke testing only checked pipeline validity; it did **not** drive algorithm choice, hyperparameters, or ensemble design.
- Smoke outputs lived in `results/smoke_test_results.csv` only — never in `results/raw/`.
- The prior `results/raw/` files for these IDs had already been produced during the official 375-case run; this force re-run is a purity precaution, not a fix for stale smoke artifacts.

Test-set results remain **unanalyzed** until the final locked evaluation.

**Update 2026-09-01:** Final locked ensemble evaluation completed on combined test n=194. See [`docs/ENSEMBLE_TEST_RESULTS.md`](ENSEMBLE_TEST_RESULTS.md).

## Dataset expansion (RE2) — 2026-08-24

### Motivation
Increase statistical power beyond RE1 validation n=262 by adding RE2 metric-only cases using the **identical** preprocessing pipeline (same window logic, same service-level aggregation).

### RE2 scope
- **Systems:** Same three as RE1 (Online Boutique, Sock Shop, Train Ticket) — `RE2-OB`, `RE2-SS`, `RE2-TT`
- **Cases:** **270** official cases (90 per system); **excludes** bundled demo dir `multi-source-data`
- **Fault types:** cpu, mem, disk, delay, loss, **socket** (6 types vs RE1's 5)
- **Data location:** `data/RE2/` (gitignored; downloaded via RCAEval utilities)
- **Preprocessing:** Same `PreprocessConfig` / service-level pipeline as RE1; logs/traces ignored

### RE3 — out of main pool
- **Decision:** RE3 (90 cases, code-level faults f1–f5) is **not** merged into the main validation/test pool
- **Use:** Separate standalone robustness check after RE1+RE2 main evaluation is finalized

### Dual-split protocol (RE1 frozen + independent RE2)

**RE1 split (frozen — never reshuffled):**
| Split | n | Files |
|-------|---|-------|
| Validation | 262 | `data/splits/validation_ids.txt` |
| Test | 113 | `data/splits/test_ids.txt` |
| CV folds (RE1-only, historical) | 5-fold | `data/splits/validation_folds.json` |

RE1's original 113 test cases were **never reshuffled or reused in validation**.

**RE2 split (new, independent — created 2026-08-24):**
- **Method:** `StratifiedShuffleSplit`, stratify `system|fault`, seed **42**, 70/30
- **Excluded:** `multi-source-data` demo case under `RE2-OB/checkoutservice_cpu/`
- **Files:**
  - `data/splits/re2_validation_ids.txt`
  - `data/splits/re2_test_ids.txt`
  - `data/splits/re2_split_manifest.json`

| Split | n | RE2-OB | RE2-SS | RE2-TT |
|-------|---|--------|--------|--------|
| Validation | 189 | 64 | 62 | 63 |
| Test | 81 | 26 | 28 | 27 |

| Fault | Validation | Test |
|-------|------------|------|
| cpu | 31 | 14 |
| delay | 32 | 13 |
| disk | 31 | 14 |
| loss | 32 | 13 |
| mem | 31 | 14 |
| socket | 32 | 13 |

**Combined pools (for ensemble CV and final test):**
| Pool | Composition | n | File |
|------|-------------|---|------|
| Combined validation | RE1 val (262) + RE2 val (189) | **451** | `data/splits/combined_validation_ids.txt` |
| Combined test (locked) | RE1 test (113) + RE2 test (81) | **194** | `data/splits/combined_test_ids.txt` |
| Combined CV folds | Fresh 5-fold on 451 validation | 5 | `data/splits/combined_validation_folds.json` |

- **Manifest:** `data/splits/combined_split_manifest.json`
- **CV rule:** Regenerated **fresh** 5-fold CV on all 451 combined validation cases (RE1-only folds in `validation_folds.json` preserved for reference only)
- **Ensemble fault types:** Extended to include **socket** (`src/ensemble/weights.py` → `FAULT_TYPES`)
- **Analysis rule:** Ensemble weight search / CV on **combined validation only**; combined test evaluated **once** at the very end after weights are finalized
- **Creation script:** `scripts/create_expansion_splits.py`

### 2026-09-01 — Primary ensemble method locked

**Decision:** Fixed-weight ensembling is the **primary** method for final test evaluation and thesis reporting.

**Rationale:**
- Strongest AC@5 on combined validation (451 cases): fixed 0.410 vs Borda 0.399 vs conditional 0.397 (5-fold CV holdout)
- Socket ablation confirms this is **not** a socket-driven artifact: without socket (n=419), fixed still leads AC@5 (0.408 vs 0.398 conditional)
- Conditional and Borda remain in the final test report as pre-registered comparison/ablation methods

**Weight fitting rule for test:** Fit fixed and conditional models on **all 451 combined validation cases** (seed=42); evaluate once on **194 combined test cases**. No further model changes after this evaluation.
