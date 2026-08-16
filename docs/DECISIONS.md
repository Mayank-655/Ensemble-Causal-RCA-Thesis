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
- **Primary:** Weighted voting
- **Ablation:** Simple rank averaging (Borda-style)
- **Location:** `src/ensemble/` (standalone, well-documented novel contribution)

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
