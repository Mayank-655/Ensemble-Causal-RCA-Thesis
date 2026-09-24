# Advisor feedback: mathematical formalization (Group B) and statistical rigor (Group C)

**Generated:** 2026-09-24  
**Source:** Extracted from `src/algorithms/`, `src/ensemble/`, and on-disk significance artifacts. No thesis document files were modified when this report was produced.

**Artifacts referenced:**

- `results/ensemble_significance.csv` (Section 6.2.3, RE1-only validation OOF)
- `results/ensemble_significance_combined.csv` (Section 6.3.2, combined validation OOF)
- `results/ensemble_test_significance.csv` (Section 6.4.1, final test)
- `results/_advisor_c1_c2.txt` (Shapiro–Wilk and Holm computation log)

---

## Group B — Mathematical formalization

### B1. Hyperparameter table

**Naming note:** Reported baselines are `pc`, `lingam`, and `granger` in `src/algorithms/`. There is **no neural RUN implementation** in this repository. The third method is **pairwise Granger causality (statsmodels) + PageRank**, exposed as `run_granger`. All reported runs invoke algorithms as `ALGORITHMS[algorithm](prepared.data)` with **no extra keyword arguments** (`scripts/run_baselines.py`, line 102).

#### PC (`src/algorithms/pc.py`)

| Algorithm | Parameter | Value | Source |
|-----------|-----------|-------|--------|
| PC | Conditional independence test | `fisherz` (Fisher's Z) | `pc.py` L27 |
| PC | Significance level `alpha` | `0.05` | `pc.py` L17, L26, L42 |
| PC | Stable PC variant | `stable=True` | `pc.py` L28 |
| PC | `show_progress` | `False` | `pc.py` L29 |
| PC | `node_names` | Metric column names from preprocessed data | `pc.py` L30 |
| PC | `uc_rule` | `0` (causal-learn default; not overridden in call) | `pc()` signature |
| PC | `uc_priority` | `2` (default) | `pc()` signature |
| PC | `max_k` (max conditioning set size) | `None` (causal-learn default) | `pc()` signature |
| PC | `mvpc` | `False` (default) | `pc()` signature |

**Why this configuration:** Fisher-Z PC at α = 0.05 with stable PC matches the standard causal-learn / RCAEval-style constraint-based baseline; PageRank is applied afterward because PC returns a graph, not a ranked root-cause list (`pc.py` L46–47).

#### LiNGAM (`src/algorithms/lingam.py`)

| Algorithm | Parameter | Value | Source |
|-----------|-----------|-------|--------|
| LiNGAM | Variant | **DirectLiNGAM** (`causal-learn`) | `lingam.py` L9, L27–28 |
| LiNGAM | `random_state` | `None` (default) | `DirectLiNGAM.__init__` signature |
| LiNGAM | `prior_knowledge` | `None` (default) | same |
| LiNGAM | `apply_prior_knowledge_softly` | `False` (default) | same |
| LiNGAM | `measure` | `'pwling'` (default) | same |
| LiNGAM | Solver / convergence | Not set in repo — uses `DirectLiNGAM.fit()` defaults | `lingam.py` L28 |

**Why this configuration:** DirectLiNGAM is preferred over ICA-LiNGAM for speed/stability on modest service-level graphs (`lingam.py` L20–21).

#### Granger (third baseline; not neural RUN) (`src/algorithms/granger.py`)

| Algorithm | Parameter | Value | Source |
|-----------|-----------|-------|--------|
| Granger | Test | `statsmodels.tsa.stattools.grangercausalitytests` (pairwise) | `granger.py` L10, L38–41 |
| Granger | `maxlag` | `2` | `granger.py` L19, L59–60 |
| Granger | Edge threshold `p_threshold` | `0.05` | `granger.py` L20, L49, L60 |
| Granger | Per-lag decision | Edge j → i if **mean** of p-values in `test_res[0]` at that lag `< p_threshold` | `granger.py` L46–51 |
| Granger | PageRank damping | `alpha=0.85` (NetworkX, passed explicitly) | `base.py` L63 |

**Why this configuration:** Pairwise Granger on service-level columns keeps graphs tractable; PageRank follows the same RCAEval-style graph→ranking pattern as PC/LiNGAM (`base.py` L4–5).

**RUN paper:** No RUN neural architecture, training hyperparameters, or personalized PageRank step from a RUN paper appears in `src/algorithms/`.

---

### B2. Graph / coefficients → ranked list

Shared preprocessing: `metric_matrix(data)` → matrix \(X \in \mathbb{R}^{T \times n}\), node names `names` (all columns except `time`) (`base.py` L31–40).

All three algorithms share: **PageRank on a directed graph**, then **service collapse**.

#### Shared: PageRank + service collapse

**Graph from adjacency** (`adj[i,j] ∈ {0,1}`):

```python
# src/algorithms/base.py (pagerank_ranks)
G = nx.DiGraph()
G.add_nodes_from(range(n))
for i in range(n):
    for j in range(n):
        if adj[i, j] != 0:
            G.add_edge(j, i)   # edge j → i
scores = nx.pagerank(G, alpha=0.85)
ranked_idx = sorted(scores.keys(), key=lambda i: scores[i], reverse=True)
ranked_metrics = [node_names[i] for i in ranked_idx]
```

**Service ranking** (`src/preprocessing/service_level.py`, `collapse_ranks_to_services`):

Walk `ranked_metrics` in order; append `service_name_from_column(col)` (split on first `_`) if not yet seen.

#### PC

1. `cg = pc(data, alpha=0.05, indep_test="fisherz", stable=True, show_progress=False, node_names=node_names)`
2. `g = cg.G.graph`; set `adj[i,j] = 1` iff `g[i,j] != 0`
3. `ranked_metrics = pagerank_ranks(adj, names)`
4. `ranked_services = collapse_ranks_to_services(ranked_metrics)`

#### LiNGAM

1. `model = DirectLiNGAM(); model.fit(mat)`
2. `adj = (abs(model.adjacency_matrix_) > 0).astype(int)`
3. Same PageRank + collapse as PC

Signed LiNGAM coefficients are **binarized** before PageRank; ranking uses topology only, not coefficient magnitudes.

#### Granger

For each ordered pair \((i,j)\), \(i \neq j\):

```python
# src/algorithms/granger.py
out = grangercausalitytests(data[[names[i], names[j]]], maxlag=2, verbose=False)
for _, test_res in out.items():
    pvals = [v[1] for _, v in test_res[0].items()]
    if pvals and (sum(pvals) / len(pvals)) < 0.05:
        adj[i, j] = 1   # j Granger-causes i
ranked_metrics = pagerank_ranks(adj, names)
ranked_services = collapse_ranks_to_services(ranked_metrics)
```

**Not implemented:** RUN-style personalized PageRank on Granger weights; only binary adjacency + standard PageRank.

---

### B3. Ensemble scoring function

#### Shrinkage formula — not implemented

There is **no** partial-pooling formula of the form:

\[
\text{final\_weight}(f) = \alpha \cdot w^{\text{local}}_f + (1-\alpha) \cdot w^{\text{global}}
\]

No such α grid search exists in `src/ensemble/`.

**Actual conditional model:** a separate **3-way softmax weight vector per fault type**, with all parameters fit **jointly** by differential evolution (`src/ensemble/weights.py`).

#### Weight constraints and parameterization

Algorithms: \(\mathcal{A} = \{\text{pc}, \text{lingam}, \text{granger}\}\) (`combine.py` L12).

Free logits \((z_{\text{pc}}, z_{\text{lingam}})\) with \(z_{\text{granger}} \equiv 0\):

\[
w_a = \frac{e^{z_a}}{\sum_{a' \in \mathcal{A}} e^{z_{a'}}}, \quad z_{\text{granger}} = 0
\]

Implementation:

```python
# src/ensemble/weights.py (_weights_from_logits2)
logits = np.array([x[0], x[1], 0.0], dtype=float)
w = softmax(logits)
return {a: float(w[i]) for i, a in enumerate(ALGORITHMS)}
```

**Constraints:** \(w_a \geq 0\), \(\sum_a w_a = 1\). Logits searched in \([-4, 4]\) per free dimension.

| Model | Parameters | Notes |
|-------|------------|--------|
| Fixed | 2 free logits → one \(w\) for all cases | `FixedWeightModel` |
| Conditional | 12 free logits (6 faults × 2) → \(w_f\) per fault | `FAULT_TYPES`: cpu, delay, disk, loss, mem, socket |
| Unseen fault | \(w(a) = 1/3\) | `weights.py` L129–131 |

#### Weight selection procedure

**Objective (maximize Avg@5 on training cases):**

\[
\text{Avg@5} = \frac{1}{n}\sum_{\text{cases } c}\ \frac{1}{5}\sum_{k=1}^{5} \mathbf{1}[\text{root}(c) \in \text{top-}k(\text{ensemble rank for } c)]
\]

Optimizer: `scipy.optimize.differential_evolution` on **negative** Avg@5.

| Model | Bounds | DE settings in code |
|-------|--------|---------------------|
| Fixed | 2 × \([-4, 4]\) | `seed`, `polish=True`, `workers=1`, `updating="immediate"`; SciPy defaults `maxiter=1000`, `popsize=15` |
| Conditional | 12 × \([-4, 4]\) | Same + `maxiter=50`, `popsize=12` |

CV: fit per fold on train IDs; significance uses OOF holdout hits (`scripts/run_ensemble_significance.py`). Final test: fit once on all 451 validation cases, `seed=42` (`scripts/run_ensemble_test.py`).

#### Final combination formulas

Let \(r_a(s)\) = 0-based rank of service \(s\) in algorithm \(a\)'s list (missing → `len(ranking)`).

**Weighted ensemble (Fixed & Conditional):**

\[
\text{score}(s) = \sum_{a \in \mathcal{A}} \frac{w_a}{r_a(s) + 1}
\]

Conditional uses \(w = w_f\) where \(f = \text{root\_fault}(\text{case})\).

```python
# src/ensemble/combine.py
scores[svc] = scores.get(svc, 0.0) + w / (r + 1.0)
return [s for s, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
```

Ties: higher score first; then service name ascending.

**Borda (rank averaging):**

For list length \(L\) per algorithm:

\[
\text{Borda}(s) = \sum_{a \in \mathcal{A}} \bigl(L - r_a(s)\bigr)
\]

```python
# src/ensemble/combine.py (borda_combine)
for rank, svc in enumerate(ranking):
    scores[svc] = scores.get(svc, 0.0) + float(L - rank)
return [s for s, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
```

---

## Group C — Statistical rigor

### C1. Normality check (Shapiro–Wilk)

**What was tested:** Per-case binary hit indicators \(h_i \in \{0,1\}\) at AC@\(k\) for method A, method B, and paired difference \(d_i = h_i^{(A)} - h_i^{(B)}\), matching `scripts/run_ensemble_significance.py` (validation OOF) and `results/ensemble_test_per_case.json` (test).

**Rule:** Reject normality if \(p < 0.05\).

**Overall verdict:** **All 57 Shapiro–Wilk tests reject normality** (\(p \ll 0.05\)). Expected for Bernoulli hit@\(k\) outcomes.

#### Summary (representative rows)

| Pool | Comparison | Distribution | n | Shapiro W | p | Verdict |
|------|------------|--------------|---|-----------|---|---------|
| RE1 val OOF | Cond vs Fixed @ AC@1 | paired diff | 262 | 0.346 | 1.41×10⁻²⁹ | Not normal |
| RE1 val OOF | Cond vs Fixed @ AC@5 | paired diff | 262 | 0.576 | 8.01×10⁻²⁵ | Not normal |
| Combined val OOF | Cond vs Fixed @ AC@3 | paired diff | 451 | 0.576 | 1.19×10⁻³¹ | Not normal |
| Combined val OOF | Cond vs Borda @ AC@3 | paired diff | 451 | 0.596 | 4.67×10⁻³¹ | Not normal |
| Final test | Fixed vs Borda @ AC@1 | paired diff | 194 | 0.470 | 9.36×10⁻²⁴ | Not normal |
| Final test | Cond vs Fixed @ AC@5 | paired diff | 194 | 0.579 | 1.69×10⁻²¹ | Not normal |

Full per-distribution log: `results/_advisor_c1_c2.txt` (lines 1–64).

---

### C2. Multiple comparisons (Holm–Bonferroni)

#### Inventory: all reported p-values (21 comparisons × 3 test types = 63)

**Section 6.2.3 — RE1-only validation** (`results/ensemble_significance.csv`)

| Metric | Comparison | Wilcoxon p | paired t p | McNemar p |
|--------|------------|------------|------------|-----------|
| AC@1 | Cond vs Fixed | 0.394 | 0.395 | 0.523 |
| AC@1 | Cond vs Borda | 0.577 | 0.578 | 0.711 |
| AC@3 | Cond vs Fixed | 0.537 | 0.538 | 0.644 |
| AC@3 | Cond vs Borda | 0.405 | 0.406 | 0.488 |
| AC@5 | Cond vs Fixed | 0.170 | 0.170 | 0.222 |
| AC@5 | Cond vs Borda | 0.211 | 0.212 | 0.260 |

**Section 6.3.2 — Combined validation** (`results/ensemble_significance_combined.csv`)

| Metric | Comparison | Wilcoxon p | paired t p | McNemar p |
|--------|------------|------------|------------|-----------|
| AC@1 | Cond vs Fixed | 0.077 | 0.077 | 0.110 |
| AC@1 | Cond vs Borda | 0.274 | 0.275 | 0.349 |
| AC@3 | Cond vs Fixed | **0.014** | **0.014** | **0.018** |
| AC@3 | Cond vs Borda | **0.010** | **0.010** | **0.013** |
| AC@5 | Cond vs Fixed | 0.527 | 0.528 | 0.598 |
| AC@5 | Cond vs Borda | 0.922 | 0.922 | 1.000 |

**Section 6.4.1 — Final test** (`results/ensemble_test_significance.csv`)

| Metric | Comparison | Wilcoxon p | paired t p | McNemar p |
|--------|------------|------------|------------|-----------|
| AC@1 | Cond vs Fixed | 1.000 | 1.000 | 1.000 |
| AC@1 | Cond vs Borda | 0.059 | 0.059 | 0.087 |
| AC@1 | Fixed vs Borda | **0.041** | **0.041** | 0.064 |
| AC@3 | Cond vs Fixed | 0.117 | 0.117 | 0.169 |
| AC@3 | Cond vs Borda | 1.000 | 1.000 | 1.000 |
| AC@3 | Fixed vs Borda | 0.228 | 0.229 | 0.291 |
| AC@5 | Cond vs Fixed | 0.063 | 0.063 | 0.090 |
| AC@5 | Cond vs Borda | 0.564 | 0.565 | 0.665 |
| AC@5 | Fixed vs Borda | 0.317 | 0.318 | 0.392 |

#### Holm–Bonferroni: family = all 21 Wilcoxon tests (thesis primary)

| Section | Metric | Comparison | Original p | Holm-corrected p | Significant @ α=0.05? |
|---------|--------|------------|------------|------------------|------------------------|
| 6.3.2 | AC@3 | Cond vs Borda | 0.00965 | 0.203 | No |
| 6.3.2 | AC@3 | Cond vs Fixed | 0.0139 | 0.278 | No |
| 6.4.1 | AC@1 | Fixed vs Borda | 0.0412 | 0.783 | No |
| 6.4.1 | AC@1 | Cond vs Borda | 0.0588 | 1.000 | No |
| 6.4.1 | AC@5 | Cond vs Fixed | 0.0630 | 1.000 | No |
| 6.3.2 | AC@1 | Cond vs Fixed | 0.0771 | 1.000 | No |
| *(remaining 15 tests)* | | | ≥ 0.170 | 1.000 | No |

**Result:** After Holm correction over the full Wilcoxon family, **no comparison remains significant at α = 0.05** (including combined-validation AC@3 and test Fixed vs Borda at AC@1).

#### Holm–Bonferroni: paired t-test family (m = 21)

Same pattern: smallest Holm-corrected p ≈ 0.200 (Cond vs Borda @ AC@3, combined); **none significant @ 0.05**.

#### Holm–Bonferroni: McNemar family (m = 21)

Smallest Holm-corrected p ≈ 0.266 (Cond vs Borda @ AC@3, combined); **none significant @ 0.05**.

Holm on all **63** p-values together is more conservative; still **zero** significant at 0.05.

Full Holm tables: `results/_advisor_c1_c2.txt` (lines 89–157).

---

### C1 + C2: Recommendation (advisor draft — you decide)

1. **Paired t-tests on AC@k hits:** Outcomes are binary; Shapiro–Wilk rejects normality everywhere. Prefer **Wilcoxon signed-rank** on paired differences; **McNemar** is also appropriate for paired hit/miss discordances (already in CSVs).

2. **Primary inferential report:** Wilcoxon with **Holm correction across the pre-specified family of 21 Wilcoxon comparisons** (or justify section-wise families if advisors prefer).

3. **Paired t in thesis:** Not normality-based here; t and Wilcoxon p-values are numerically close on stored results but t adds little independent justification.

4. **Uncorrected significance:** Combined validation AC@3 (p ≈ 0.01) and test Fixed vs Borda AC@1 (p ≈ 0.041) **do not survive** Holm over the full thesis Wilcoxon set.

---

## Code reference index

| Topic | Path |
|-------|------|
| PC | `src/algorithms/pc.py` |
| LiNGAM | `src/algorithms/lingam.py` |
| Granger | `src/algorithms/granger.py` |
| PageRank ranking | `src/algorithms/base.py` |
| Service collapse | `src/preprocessing/service_level.py` |
| Borda / weighted combine | `src/ensemble/combine.py` |
| Weight models | `src/ensemble/weights.py` |
| Significance tests | `scripts/run_ensemble_significance.py` |
| Baseline runner | `scripts/run_baselines.py` |
