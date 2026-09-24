# Project Status

**Last updated:** 2026-09-24

## Research question

Does an ensemble of PC, LiNGAM, and Granger (fixed-weight primary; conditional and Borda as comparisons) improve root-cause localization on RCAEval metric-only cases (RE1 + RE2)?

## Current status — **main evaluation complete**

| Milestone | Status |
|-----------|--------|
| RE1 baselines (375 × 3 algos) | Done — `results/raw/` |
| RE2 baselines (270 × 3 algos) | Done — `results/progress_re2.log` |
| RE1 + RE2 validation summaries | Done — `docs/BASELINE_RESULTS.md`, `docs/RE2_BASELINE_RESULTS.md` |
| Combined ensemble CV (n=451) | Done — `docs/ENSEMBLE_CV_RESULTS_COMBINED.md` |
| Socket ablation | Done — `results/ensemble_cv_socket_ablation.json` |
| Primary method locked (fixed weights) | Done — `docs/DECISIONS.md` (2026-09-01) |
| Final combined test (n=194, one shot) | Done — `docs/ENSEMBLE_TEST_RESULTS.md` |
| Advisor formalization / stats extract | Done — `docs/ADVISOR_GROUP_B_C.md` |
| RE3 robustness (optional) | Not started |
| Thesis PDF in repo | Out of scope — see `docs/THESIS_INDEX.md` |

## Professor / reviewer entry point

Start here: **[`docs/THESIS_INDEX.md`](THESIS_INDEX.md)**

## Locked decisions

See [`DECISIONS.md`](DECISIONS.md).
