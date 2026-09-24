# RE2 baseline results (validation set only)

**Date:** 2026-09-01  
**Scope:** RE2 metric-only baselines — PC, LiNGAM, Granger — service-level metrics  
**Split:** independent RE2 split, seed `42` → **189** validation / **81** test  
**Rule:** Test-set accuracies are **not** reported here (held out for final evaluation)

Source CSVs: `results/validation_summary_re2/`

---

## Overall (validation, n=189)

| Algorithm | n | AC@1 | AC@3 | AC@5 | Avg@5 | mean runtime (s) |
|-----------|---|------|------|------|-------|------------------|
| Granger | 189 | 0.069 | 0.280 | **0.492** | **0.284** | 20.0 |
| LiNGAM | 189 | 0.063 | 0.259 | 0.407 | 0.238 | 66.5 |
| PC | 189 | 0.079 | 0.180 | 0.339 | 0.200 | 49.9 |

**RE1 comparison (n=262):** Granger AC@5=0.389, LiNGAM=0.427, PC=0.454. RE2 Granger is stronger overall; PC is weaker on RE2.

---

## By fault type (validation)

| Fault | Algorithm | n | AC@1 | AC@3 | AC@5 |
|-------|-----------|---|------|------|------|
| cpu | Granger | 31 | 0.000 | 0.097 | 0.258 |
| cpu | LiNGAM | 31 | 0.065 | 0.161 | 0.258 |
| cpu | PC | 31 | 0.065 | 0.161 | 0.226 |
| delay | Granger | 32 | 0.094 | 0.281 | 0.500 |
| delay | LiNGAM | 32 | 0.031 | 0.281 | **0.531** |
| delay | PC | 32 | 0.063 | 0.156 | 0.406 |
| disk | Granger | 32 | 0.065 | 0.290 | 0.484 |
| disk | LiNGAM | 31 | 0.032 | 0.258 | 0.419 |
| disk | PC | 31 | 0.032 | 0.097 | 0.226 |
| loss | Granger | 32 | 0.031 | 0.188 | **0.531** |
| loss | LiNGAM | 32 | 0.063 | 0.250 | 0.312 |
| loss | PC | 32 | 0.125 | 0.281 | 0.406 |
| mem | Granger | 31 | **0.161** | **0.452** | **0.710** |
| mem | LiNGAM | 31 | 0.097 | 0.258 | 0.419 |
| mem | PC | 31 | 0.065 | 0.194 | 0.355 |
| socket | Granger | 32 | 0.063 | 0.375 | 0.469 |
| socket | LiNGAM | 32 | 0.094 | 0.344 | **0.500** |
| socket | PC | 32 | 0.125 | 0.188 | 0.406 |

**New fault type (socket):** LiNGAM leads AC@5; Granger strong at AC@3.

---

## By system (validation)

| System | Algorithm | n | AC@1 | AC@3 | AC@5 |
|--------|-----------|---|------|------|------|
| RE2-OB | Granger | 64 | 0.078 | 0.219 | 0.422 |
| RE2-OB | LiNGAM | 64 | 0.063 | 0.234 | 0.391 |
| RE2-OB | PC | 64 | 0.016 | 0.125 | 0.328 |
| RE2-SS | Granger | 62 | 0.081 | 0.468 | **0.774** |
| RE2-SS | LiNGAM | 62 | 0.081 | 0.403 | 0.645 |
| RE2-SS | PC | 62 | **0.226** | 0.387 | 0.645 |
| RE2-TT | Granger | 63 | 0.048 | 0.159 | 0.286 |
| RE2-TT | LiNGAM | 63 | 0.048 | 0.143 | 0.190 |
| RE2-TT | PC | 63 | 0.000 | 0.032 | 0.048 |

**Sanity check vs RE1:** Same qualitative pattern — Sock Shop strongest, Train Ticket weakest, Online Boutique moderate. RE2 is compatible with RE1 for pooling.
