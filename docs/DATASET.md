# Dataset access (RE1 / RE2)

Raw benchmark telemetry is **not stored in this Git repository** (size + licensing via RCAEval).

## What is tracked here

- `data/splits/` — validation/test case IDs, manifests, 5-fold CV JSON for ensemble search
- Documentation in [`DECISIONS.md`](DECISIONS.md) (case counts, stratification, seeds)

## What you must download locally

| Dataset | Cases | Path after download | Fault types |
|---------|-------|---------------------|-------------|
| RE1 | 375 | `data/RE1/` | cpu, mem, disk, delay, loss |
| RE2 | 270 | `data/RE2/` | above + **socket** |

Follow upstream instructions in [`SETUP.md`](SETUP.md) and the [RCAEval README](../README.md).

## Layout (per case)

```
data/RE1/RE1-SS/carts_mem/2/
  data.csv
  inject_time.txt
```

Preprocessing matches RCAEval harness windowing (see `DECISIONS.md`).

## Combined pools used in thesis

| Pool | n | File |
|------|---|------|
| Combined validation | 451 | `data/splits/combined_validation_ids.txt` |
| Combined test (locked) | 194 | `data/splits/combined_test_ids.txt` |

RE1 test (113) and RE2 test (81) were never merged into validation.
