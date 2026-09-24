# Thesis code reference (Chapters 5–6)

**Purpose:** Authoritative map from thesis Methodology (Chapter 5) and Results (Chapter 6) to **exact source files and functions** in this repository. When the thesis says “see the project repository,” start here.

**Companion docs:** [`THESIS_INDEX.md`](THESIS_INDEX.md) (navigation), [`DECISIONS.md`](DECISIONS.md) (protocol), [`ADVISOR_GROUP_B_C.md`](ADVISOR_GROUP_B_C.md) (formalization + stats tables).

**Line numbers** refer to the repository state at the time this document was generated; cite file paths in the thesis and verify line numbers against the tagged commit if needed.

---

## Section 1: Data pipeline (Thesis §5.2)

| Topic | File | One-line description | Key function(s) |
|-------|------|----------------------|-----------------|
| Service-level aggregation | `src/preprocessing/service_level.py` | Collapse raw Prometheus columns to `{service}_{cpu,mem,latency}` | `to_service_level`, `split_service_metric`, `should_drop_service` |
| Full case preprocessing | `src/preprocessing/pipeline.py` | Load metrics, window, aggregate, optional normalize | `prepare_case`, `parse_root_cause_from_path` |
| Window around fault injection | `src/preprocessing/pipeline.py` | RCAEval-style pre/post rows around `inject_time` | `window_around_inject` |
| Missing values / latency-50 drop | `src/preprocessing/pipeline.py` | Align with RCAEval harness defaults | `apply_missing_value_policy`, `drop_latency_50_columns` |
| Config defaults | `src/preprocessing/config.py` | Window length, service-level mode, seed-related settings | `PreprocessConfig`, `expected_points_per_side` |
| Case discovery & load | `src/preprocessing/load_cases.py` | Find cases; load CSV/JSON metrics; exclude RE2 demo | `discover_cases`, `load_metrics`, `RE2_EXCLUDE_CASE_DIR_NAMES` |
| RE1 splits (frozen) | `src/preprocessing/splits.py` | 70/30 stratified val/test + 5-fold CV on RE1 val | `create_splits`, `load_split_ids` |
| RE2 splits | `src/preprocessing/splits.py` | Independent RE2 val/test (excludes `multi-source-data`) | `create_re2_splits`, `load_re2_split_ids` |
| Combined pools | `src/preprocessing/splits.py` | Merge val/test; fresh 5-fold on 451 validation cases | `create_combined_splits`, `load_combined_split_ids` |
| Split creation CLI | `scripts/create_expansion_splits.py` | Write `data/splits/*` manifests and ID lists | `main` |

### Window extraction (`window_around_inject`)

**File:** `src/preprocessing/pipeline.py` (lines 66–81)

```python
def window_around_inject(
    df: pd.DataFrame,
    inject_time: int,
    points_per_side: int,
) -> Tuple[pd.DataFrame, int, int]:
    """
    Keep ``points_per_side`` rows before and after inject_time (RCAEval style).

    Returns the concatenated window plus how many pre/post rows were actually found.
    """
    if "time" not in df.columns:
        raise ValueError("window_around_inject requires a time column")
    pre = df[df["time"] < inject_time].tail(points_per_side)
    post = df[df["time"] >= inject_time].head(points_per_side)
    windowed = pd.concat([pre, post], ignore_index=True)
    return windowed, len(pre), len(post)
```

Called from `prepare_case` after missing-value handling (lines 167–168).

---

## Section 2: Baseline algorithms (Thesis §5.3.2–5.3.3)

| Component | File | Key symbol |
|-----------|------|------------|
| PC adjacency | `src/algorithms/pc.py` | `_pc_adjacency`, `run_pc` |
| LiNGAM adjacency | `src/algorithms/lingam.py` | `run_lingam` |
| Granger adjacency | `src/algorithms/granger.py` | `_granger_adjacency`, `run_granger` |
| PageRank ranking | `src/algorithms/base.py` | `pagerank_ranks`, `metric_matrix` |
| Service collapse | `src/preprocessing/service_level.py` | `collapse_ranks_to_services` |
| Baseline runner | `scripts/run_baselines.py` | `main`, `run_one_algorithm` |

### PC — `_pc_adjacency`

**File:** `src/algorithms/pc.py` (lines 17–39)

```python
def _pc_adjacency(data: np.ndarray, node_names: List[str], alpha: float = 0.05) -> np.ndarray:
    """
    Run PC and convert causal-learn's graph encoding into a 0/1 adjacency.

    causal-learn uses: -1 / 1 for directed edges and -1 / -1 for undirected.
    We keep an edge whenever any association is present so PageRank can run.
    """
    cg = pc(
        data,
        alpha=alpha,
        indep_test="fisherz",
        stable=True,
        show_progress=False,
        node_names=node_names,
    )
    g = np.asarray(cg.G.graph)
    n = g.shape[0]
    adj = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            if g[i, j] != 0:
                adj[i, j] = 1
    return adj
```

### LiNGAM — adjacency in `run_lingam`

**File:** `src/algorithms/lingam.py` (lines 27–30)

```python
        model = DirectLiNGAM()
        model.fit(mat)
        adj = np.asarray(model.adjacency_matrix_)
        adj = (np.abs(adj) > 0).astype(int)
```

### Granger — `_granger_adjacency` (complete)

**File:** `src/algorithms/granger.py` (lines 17–54)

```python
def _granger_adjacency(
    data: pd.DataFrame,
    maxlag: int = 2,
    p_threshold: float = 0.05,
) -> np.ndarray:
    """
    Build a directed adjacency where edge j -> i exists if j Granger-causes i.

    Pairwise tests are expensive in the number of metrics; service-level columns
    keep this tractable for the thesis experiments.
    """
    names = list(data.columns)
    n = len(names)
    adj = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    out = grangercausalitytests(
                        data[[names[i], names[j]]],
                        maxlag=maxlag,
                        verbose=False,
                    )
                except Exception:
                    continue
            caused = False
            for _, test_res in out.items():
                # Average p-values across available tests at this lag.
                pvals = [v[1] for _, v in test_res[0].items()]
                if pvals and (sum(pvals) / len(pvals)) < p_threshold:
                    caused = True
                    break
            if caused:
                adj[i, j] = 1
    return adj
```

### PageRank — `pagerank_ranks` (complete)

**File:** `src/algorithms/base.py` (lines 43–65)

```python
def pagerank_ranks(adjacency: np.ndarray, node_names: Sequence[str]) -> List[str]:
    """
    Rank nodes by PageRank on the causal graph.

    If the graph has no edges, fall back to the original column order so the
    caller still receives a complete ranking (same spirit as RCAEval fallbacks).
    """
    n = len(node_names)
    if adjacency is None or adjacency.size == 0 or int(np.asarray(adjacency).sum()) == 0:
        return list(node_names)

    adj = np.asarray(adjacency, dtype=float)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(n):
            if adj[i, j] != 0:
                # Treat i <- j or i -> j consistently as an edge into i's score mass.
                G.add_edge(j, i)

    scores = nx.pagerank(G, alpha=0.85)
    ranked_idx = sorted(scores.keys(), key=lambda i: scores[i], reverse=True)
    return [node_names[i] for i in ranked_idx]
```

### Service collapse — `collapse_ranks_to_services` (complete)

**File:** `src/preprocessing/service_level.py` (lines 168–182)

```python
def collapse_ranks_to_services(ranked_columns: Iterable[str]) -> List[str]:
    """
    Convert a ranking over metric columns into a ranking over services.

    Why: PageRank scores individual series (e.g. ``carts_cpu``); service-level
    top-k accuracy needs unique services in first-seen order.
    """
    services: List[str] = []
    seen: Set[str] = set()
    for col in ranked_columns:
        svc = service_name_from_column(col)
        if svc not in seen:
            seen.add(svc)
            services.append(svc)
    return services
```

### Baseline runner

**File:** `scripts/run_baselines.py`

- **`run_one_algorithm`:** runs `ALGORITHMS[algorithm](prepared.data)` after `prepare_case`; writes `results/raw/{stem}__{algo}.json` with `ranked_services`, `hit_at_1/3/5`, `split`.
- **`main`:** iterates all cases for `--dataset re1` or `re2`; uses `split_membership` from `data/splits/`.

---

## Section 3: Ensemble design (Thesis §5.4.1–5.4.3)

| Component | File | Key symbol |
|-----------|------|------------|
| Algorithm set | `src/ensemble/combine.py` | `ALGORITHMS = ("pc", "lingam", "granger")` |
| Softmax weights | `src/ensemble/weights.py` | `_weights_from_logits2` |
| Fixed weights | `src/ensemble/weights.py` | `FixedWeightModel.fit` |
| Conditional weights | `src/ensemble/weights.py` | `ConditionalWeightModel.fit`, `FAULT_TYPES` |
| Fit objective | `src/ensemble/weights.py` | `_eval_avg5`, `evaluate_weights_on_cases` |
| Weighted fusion | `src/ensemble/combine.py` | `weighted_reciprocal_rank_combine` |
| Borda | `src/ensemble/combine.py` | `borda_combine` |
| Load rankings for CV/test | `src/ensemble/load_cases.py` | `load_validation_bundles`, `load_test_bundles`, `subset_bundles` |

### Weight parameterisation — `_weights_from_logits2`

**File:** `src/ensemble/weights.py` (lines 35–39)

```python
def _weights_from_logits2(x: np.ndarray) -> Dict[str, float]:
    """Map 2 free logits to a 3-way softmax (last logit fixed at 0)."""
    logits = np.array([x[0], x[1], 0.0], dtype=float)
    w = softmax(logits)
    return {a: float(w[i]) for i, a in enumerate(ALGORITHMS)}
```

### Differential evolution — `FixedWeightModel.fit` (excerpt)

**File:** `src/ensemble/weights.py` (lines 98–110)

```python
        def objective(x: np.ndarray) -> float:
            w = _weights_from_logits2(x)
            return -_eval_avg5(train_cases, lambda _c: w)

        result = differential_evolution(
            objective,
            bounds=[(-4.0, 4.0), (-4.0, 4.0)],
            seed=seed,
            polish=True,
            workers=1,
            updating="immediate",
        )
        return cls(weights=_weights_from_logits2(result.x))
```

Conditional model: same optimizer with `bounds=[(-4.0, 4.0)] * 12`, `maxiter=50`, `popsize=12` (lines 154–164).

### Weighted reciprocal-rank fusion (complete)

**File:** `src/ensemble/combine.py` (lines 31–56)

```python
def weighted_reciprocal_rank_combine(
    ranked_by_algo: Mapping[str, Sequence[str]],
    weights: Mapping[str, float],
) -> List[str]:
    """
    Weighted ensemble: ``score(s) = sum_i w_i / (rank_i(s) + 1)``.

    Why reciprocal rank: higher placements contribute more, and the score is a
    smooth function of the discrete ranking — useful when searching weights.
    Missing services in a list get rank = len(list) (worst+1 penalty).
    """
    scores: Dict[str, float] = {}
    all_services = set()
    for algo in ALGORITHMS:
        all_services.update(ranked_by_algo[algo])

    for algo in ALGORITHMS:
        ranking = list(ranked_by_algo[algo])
        rank_of = {svc: i for i, svc in enumerate(ranking)}
        w = float(weights[algo])
        fallback = len(ranking)
        for svc in all_services:
            r = rank_of.get(svc, fallback)
            scores[svc] = scores.get(svc, 0.0) + w / (r + 1.0)

    return [s for s, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
```

### Borda (complete)

**File:** `src/ensemble/combine.py` (lines 15–28)

```python
def borda_combine(ranked_by_algo: Mapping[str, Sequence[str]]) -> List[str]:
    """
    Borda-style rank averaging (ablation baseline).

    Each algorithm awards ``L - rank`` points to a service (``L`` = list length).
    Services are sorted by total points descending. No learned weights.
    """
    scores: Dict[str, float] = {}
    for algo in ALGORITHMS:
        ranking = list(ranked_by_algo[algo])
        L = len(ranking)
        for rank, svc in enumerate(ranking):
            scores[svc] = scores.get(svc, 0.0) + float(L - rank)
    return [s for s, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
```

---

## Section 4: Evaluation and statistics (Thesis §5.5; Results §6.1–6.4)

| Task | Script / module | Output artifacts |
|------|-----------------|------------------|
| AC@k metrics | `src/evaluation/topk.py` | `hit_at_k`, `average_at_k`, `ScoreBoard` |
| Baseline comparison tables | `scripts/summarize_validation.py` | `results/validation_summary/`, `results/validation_summary_re2/` (via `--pool`) |
| Written baseline reports | `docs/BASELINE_RESULTS.md`, `docs/RE2_BASELINE_RESULTS.md` | — |
| Ensemble 5-fold CV | `scripts/run_ensemble_cv.py` | `results/ensemble_cv_summary*.csv`, `results/ensemble_search_log*.csv` |
| OOF significance (Wilcoxon, paired *t*, McNemar) | `scripts/run_ensemble_significance.py` | `results/ensemble_significance.csv`, `results/ensemble_significance_combined.csv` |
| Shapiro–Wilk + Holm–Bonferroni (post-hoc on CSVs) | `scripts/_advisor_stats_extract.py` | `results/_advisor_B_C_stats.json`, log `results/_advisor_c1_c2.txt` |
| Socket ablation CV | `scripts/analyze_socket_cv_ablation.py` | `results/ensemble_cv_socket_ablation.json` |
| Final locked test | `scripts/run_ensemble_test.py` | `results/ensemble_test_*.csv/json` |
| Results write-ups | `docs/ENSEMBLE_CV_RESULTS*.md`, `docs/ENSEMBLE_TEST_RESULTS.md` | — |

### Baseline tables — `scripts/summarize_validation.py`

- **`load_validation_results`:** reads `results/raw/*.json`, keeps only `case_id` in validation list and `split != test`.
- **`main`:** aggregates `ScoreBoard` by algorithm, system, fault; writes CSV under `--out-dir`.
- Pools: `--pool re1` (default), `re2`, `combined` (uses `load_split_ids`, `load_re2_split_ids`, or `load_combined_split_ids`).

### Ensemble CV — `scripts/run_ensemble_cv.py`

- Loads `load_validation_bundles` from combined folds by default (`data/splits/combined_validation_folds.json`).
- Per fold: fit `FixedWeightModel` and `ConditionalWeightModel` on train IDs; evaluate Borda, fixed, conditional on holdout.
- Writes fold log and mean±std summary CSV.

### Significance — `scripts/run_ensemble_significance.py`

- Reconstructs **out-of-fold** per-case binary hits at AC@1/3/5 for conditional, fixed, borda.
- **`paired_tests`:** Wilcoxon signed-rank (`scipy.stats.wilcoxon`), paired *t* (`ttest_rel`), McNemar (`binomtest` on discordant pairs).
- Does **not** touch the test set.

### Shapiro–Wilk and Holm–Bonferroni

**Not** part of the default ensemble CV/significance pipeline. Implemented for advisor/thesis stats review in:

- **`scripts/_advisor_stats_extract.py`** — functions `shapiro_report`, `holm_bonferroni`, `main`
- Documented tables: **`docs/ADVISOR_GROUP_B_C.md`**

Holm correction is applied **offline** to p-values already written in the significance CSVs (no re-evaluation of models).

### Socket ablation — `scripts/analyze_socket_cv_ablation.py`

Runs CV on (1) all 451 cases with locked combined folds, (2) non-socket subset with fresh stratified folds, (3) socket-only subset.

### Final test — `scripts/run_ensemble_test.py`

- Fits fixed + conditional on **all 451** validation cases (`seed=42`).
- Scores **194** combined test cases once; writes summary, per-case hits, significance (includes fixed vs borda).

---

## Section 5: Error analysis (Thesis §6.5)

| Artifact / code | Purpose |
|-----------------|--------|
| `results/raw/{case_stem}__{pc,lingam,granger}.json` | Per-case baseline rankings (`ranked_services`, `top5_services`, `hit_at_*`, metadata) |
| `results/ensemble_test_per_case.json` | Per test case: binary hits for fixed / conditional / borda at k=1,3,5 |
| `src/ensemble/load_cases.py` | Rebuild `CaseBundle` rankings from raw JSON for analysis scripts |
| `src/ensemble/combine.py` | Recompute ensemble ranks from stored `ranked_by_algo` + fitted weights (`results/ensemble_test_weights.json`) |
| `results/exports/RE1-SS__carts_mem__2_telemetry.csv` | Windowed service-level series for case-study figures (Chapter error analysis Case 1) |

### Per-case baseline JSON schema (key fields)

Produced by `scripts/run_baselines.py` → `run_one_algorithm`:

- `case_id`, `split`, `system`, `root_service`, `root_fault`, `algorithm`
- `ranked_metrics`, `ranked_services`, `top5_services`
- `hit_at_1`, `hit_at_3`, `hit_at_5`

### Per-case ensemble test JSON

Produced by `scripts/run_ensemble_test.py`:

- Keys: case IDs in `data/splits/combined_test_ids.txt`
- Values: `system`, `root_fault`, and for each method `{"1","3","5"}` hit indicators

### Illustrative comparisons (thesis prose)

No separate “error analysis” script is required: contrast methods by joining `ensemble_test_per_case.json` with rankings from `results/raw/` and weights from `results/ensemble_test_weights.json`, using the same combine functions as in Section 3.

---

## Quick command index

```bash
# Baselines (resumable)
python scripts/run_baselines.py --dataset re1
python scripts/run_baselines.py --dataset re2

# Validation summaries
python scripts/summarize_validation.py --pool re1
python scripts/summarize_validation.py --pool re2
python scripts/summarize_validation.py --pool combined

# Ensemble
python scripts/run_ensemble_cv.py
python scripts/run_ensemble_significance.py
python scripts/analyze_socket_cv_ablation.py
python scripts/run_ensemble_test.py   # locked — run once

# Optional stats extract (Shapiro / Holm)
python scripts/_advisor_stats_extract.py
```

---

*End of thesis code reference.*
