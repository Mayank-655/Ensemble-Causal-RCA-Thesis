"""
Thesis pipeline package: ensemble causal discovery for microservice RCA.

Subpackages:
- preprocessing: load/clean/window RE1 telemetry
- algorithms: PC, LiNGAM, Granger wrappers (baselines)
- ensemble: weighted voting (primary) + rank averaging (ablation)
- evaluation: top-k accuracy, tables, significance checks
"""
