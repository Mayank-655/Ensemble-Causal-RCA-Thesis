# Baseline results (validation set only)

**Date:** 2026-08-20  
**Scope:** Full RE1 baselines — PC, LiNGAM, Granger — service-level metrics  
**Split:** seed `42` → **262** validation / **113** test  
**Rule:** Test-set accuracies are **not** reported here (held out for final evaluation)

Source CSVs (regenerated from `results/raw/`):
- `results/validation_summary/overall_by_algorithm.csv`
- `results/validation_summary/by_system.csv`
- `results/validation_summary/by_fault.csv`

---

## Overall (validation, n=262)

| Algorithm | n | AC@1 | AC@3 | AC@5 | Avg@5 | mean runtime (s) |
|-----------|---|------|------|------|-------|------------------|
| PC | 262 | 0.073 | 0.244 | 0.454 | 0.256 | 48.2 |
| LiNGAM | 262 | 0.099 | 0.290 | 0.427 | 0.269 | 83.8 |
| Granger | 262 | 0.053 | 0.191 | 0.389 | 0.213 | 20.8 |

---

## (a) By fault type (validation)

| Fault | Algorithm | n | AC@1 | AC@3 | AC@5 |
|-------|-----------|---|------|------|------|
| cpu | PC | 53 | 0.038 | 0.189 | 0.415 |
| cpu | LiNGAM | 53 | 0.057 | 0.208 | 0.340 |
| cpu | Granger | 53 | 0.019 | 0.189 | 0.377 |
| delay | PC | 52 | 0.019 | 0.192 | 0.442 |
| delay | LiNGAM | 52 | 0.154 | 0.500 | 0.596 |
| delay | Granger | 52 | 0.115 | 0.250 | 0.404 |
| disk | PC | 52 | 0.135 | 0.288 | 0.481 |
| disk | LiNGAM | 52 | 0.115 | 0.250 | 0.385 |
| disk | Granger | 52 | 0.077 | 0.173 | 0.442 |
| loss | PC | 53 | 0.075 | 0.283 | 0.509 |
| loss | LiNGAM | 53 | 0.094 | 0.321 | 0.472 |
| loss | Granger | 53 | 0.057 | 0.226 | 0.434 |
| mem | PC | 52 | 0.096 | 0.269 | 0.423 |
| mem | LiNGAM | 52 | 0.077 | 0.173 | 0.346 |
| mem | Granger | 52 | 0.000 | 0.115 | 0.288 |

---

## (b) By system (validation)

| System | Algorithm | n | AC@1 | AC@3 | AC@5 |
|--------|-----------|---|------|------|------|
| RE1-OB (Online Boutique) | PC | 87 | 0.092 | 0.299 | 0.552 |
| RE1-OB | LiNGAM | 87 | 0.069 | 0.299 | 0.471 |
| RE1-OB | Granger | 87 | 0.034 | 0.115 | 0.310 |
| RE1-SS (Sock Shop) | PC | 88 | 0.102 | 0.398 | 0.716 |
| RE1-SS | LiNGAM | 88 | 0.170 | 0.420 | 0.636 |
| RE1-SS | Granger | 88 | 0.045 | 0.273 | 0.591 |
| RE1-TT (Train Ticket) | PC | 87 | 0.023 | 0.034 | 0.092 |
| RE1-TT | LiNGAM | 87 | 0.057 | 0.149 | 0.172 |
| RE1-TT | Granger | 87 | 0.080 | 0.184 | 0.264 |

---

## Brief reading notes (validation only)

- On **Sock Shop / Online Boutique**, PC and LiNGAM lead; AC@5 is strongest on Sock Shop.
- On **Train Ticket**, all three are weak; Granger is relatively best on AC@1/AC@3/AC@5 among the three (still low absolute numbers).
- By fault, **delay** is where LiNGAM stands out (AC@3=0.50, AC@5=0.60); **mem** is hardest for Granger (AC@1=0).

These patterns inform ensemble weight search on validation folds — not test evaluation.
