# Project Status

**Last updated:** 2026-07-28

## Research question
Does an ensemble of PC, LiNGAM, and Granger (weighted voting primary; rank averaging ablation) improve root-cause localization accuracy over any single algorithm on RCAEval RE1?

## Current status
**Baseline run COMPLETE (375/375).** Raw results in `results/raw/` (1125 JSON files).
Completion archive in `results/logs/`. Validation-only summary in `results/validation_summary/`.
Test-set results saved but **not analyzed**. Next: ensemble weight search on validation folds.

## Pipeline progress
| Phase | Description | Status |
|-------|-------------|--------|
| 0 | Scaffold + locked decisions | Done |
| 1 | Load and inspect RCAEval RE1 | Done |
| 2 | Preprocessing module (service-level) | Done |
| 3 | EDA | Not started |
| 4 | Baseline algorithms (PC, LiNGAM, Granger) | **Done (375/375)** |
| 5 | Baseline comparison tables | **Done (validation-only)** |
| 6 | Ensemble module (novel contribution) | Not started |
| 7 | Final evaluation + significance | Not started (test locked) |
| 8 | Error analysis / case studies | Not started |

## Phase 1 findings (short)
- Layout: `data/RE1/{RE1-OB,RE1-SS,RE1-TT}/{service}_{fault}/{1..5}/{data.csv,inject_time.txt}`
- 125 cases × 3 systems = **375**; all CSV
- Native granularity ≈ **1.0s** (not 2s)
- RCAEval default window = 600 rows/side (`length=20` with `*60//2`) ≈ **10 min** wall-clock at 1s
- Column width varies a lot (OB ~50 cols sample; SS ~400; TT ~1200) — column selection will matter later
- Inventory written to `results/re1_inventory.csv`

## Locked decisions
See [DECISIONS.md](DECISIONS.md).
