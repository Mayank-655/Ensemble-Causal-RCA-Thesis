"""
Re-run PC, DirectLiNGAM and pairwise Granger on all 645 thesis cases, this time
SAVING THE GRAPHS, and add BARO, an anomaly-based ranker, as a fourth member, so that any ranking variant (forward, reversed, PC with edge
directions) can be computed afterwards in seconds.

Work is split into shards that can run on different machines (Colab, Kaggle,
a laptop). Each (case, algorithm) job writes its own files and is skipped if
they already exist, so a shard can be restarted after a disconnect.

Usage (from the repository root):

  # 1. once, anywhere: split the 1,935 jobs between machines by CPU cores
  python scripts/rerun_with_graphs.py plan --machines kaggle:4:RE1 colab:2:RE2

  # 2. on each machine: run its shard with one worker per core
  python scripts/rerun_with_graphs.py run --shard data/shards/kaggle.txt \
      --workers 4 --out results/raw_v2 --mirror gdrive:thesis_rerun/raw_v2_kaggle

With --mirror, finished jobs, the log and the plan are copied to Google Drive every
two minutes and at the end, and a new session first restores what Drive holds.

Settings are identical to the original run (Table 5.4 of the thesis).
"""
from __future__ import annotations

import os

# One BLAS thread per worker process; must be set before numpy is imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import glob
import json
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ALGOS = ("pc", "lingam", "granger", "baro")  # baro = anomaly-based ranker (no causal graph)
OUTLIER_CAP_S = 1800.0  # cap old runtimes when planning (two unexplained outliers)


# --------------------------------------------------------------------- planning
def all_case_ids() -> list[str]:
    ids = []
    for f in ("data/splits/combined_validation_ids.txt", "data/splits/combined_test_ids.txt"):
        ids += [l.strip() for l in open(ROOT / f) if l.strip()]
    assert len(ids) == 645 and len(set(ids)) == 645, f"expected 645 case ids, got {len(ids)}"
    return ids


def old_runtime(case_id: str, algo: str) -> float:
    """Runtime from the original run, used only to balance the shards."""
    stem = case_id.replace("/", "__")
    p = ROOT / "results" / "raw" / f"{stem}__{algo}.json"
    if p.exists():
        return min(float(json.load(open(p)).get("runtime_seconds", 60.0)), OUTLIER_CAP_S)
    return 3.0 if algo == "baro" else 60.0


def cmd_plan(args) -> None:
    machines, only = [], {}
    for m in args.machines:
        parts = m.split(":")          # name:cores or name:cores:RE1 (that collection only)
        machines.append((parts[0], int(parts[1])))
        only[parts[0]] = parts[2].upper() if len(parts) > 2 else None
    jobs = [(c, a, old_runtime(c, a)) for c in all_case_ids() for a in ALGOS]
    jobs.sort(key=lambda j: -j[2])  # longest first (LPT scheduling)
    load = {n: 0.0 for n, _ in machines}
    cores = dict(machines)
    assigned = {n: [] for n, _ in machines}
    for c, a, t in jobs:
        allowed = [n for n in load if only[n] in (None, c[:3])]
        if not allowed:
            sys.exit(f"no machine takes {c[:3]} cases; add one without a collection filter")
        # put the job where it finishes earliest, given that machine's cores
        best = min(allowed, key=lambda n: (load[n] + t) / cores[n])
        assigned[best].append((c, a, t))
        load[best] += t
    out = ROOT / "data" / "shards"
    out.mkdir(parents=True, exist_ok=True)
    total = sum(load.values())
    print(f"{len(jobs)} jobs, about {total/3600:.1f} core-hours (based on the original machine)")
    for n, js in assigned.items():
        with open(out / f"{n}.txt", "w") as f:
            for c, a, _ in js:
                f.write(f"{c}\t{a}\n")
        print(f"  {n:10s} {len(js):5d} jobs  ~{load[n]/3600:5.1f} core-h  "
              f"~{load[n]/3600/cores[n]:4.1f} h wall-clock on {cores[n]} cores  -> data/shards/{n}.txt")
    print("Wall-clock estimates assume the same CPU speed as the original run; "
          "free cloud CPUs are often slower, so allow 1.5x.")


# ------------------------------------------------------------------------- jobs
_CASES = None


def _index_cases(re1_root: str, re2_root: str):
    from src.preprocessing.load_cases import RE2_SYSTEMS, discover_cases as discover_dataset_cases
    from src.preprocessing.load_re1 import discover_cases as discover_re1_cases
    from src.preprocessing.splits import case_id_from_paths

    idx = {}
    for case in discover_re1_cases(Path(re1_root)):
        idx[case_id_from_paths(case, Path(re1_root))] = (case, re1_root)
    for case in discover_dataset_cases(Path(re2_root), systems=RE2_SYSTEMS):
        idx[case_id_from_paths(case, Path(re2_root))] = (case, re2_root)
    return idx


def _pc_graph(mat, names):
    from causallearn.search.ConstraintBased.PC import pc
    cg = pc(mat, alpha=0.05, indep_test="fisherz", stable=True, show_progress=False, node_names=names)
    return np.asarray(cg.G.graph)


def run_job(case_id: str, algo: str, re1_root: str, re2_root: str, out_dir: str, split: str) -> str:
    global _CASES
    from src.algorithms.base import metric_matrix, pagerank_ranks
    from src.preprocessing.config import PreprocessConfig
    from src.preprocessing.pipeline import prepare_case
    from src.preprocessing.service_level import collapse_ranks_to_services

    stem = case_id.replace("/", "__")
    out = Path(out_dir)
    jpath, npath = out / f"{stem}__{algo}.json", out / f"{stem}__{algo}.npz"
    if jpath.exists() and npath.exists():
        return "skipped"
    if _CASES is None:
        _CASES = _index_cases(re1_root, re2_root)
    if case_id not in _CASES:
        return "missing"
    case, root = _CASES[case_id]
    prepared = prepare_case(case, config=PreprocessConfig(data_root=Path(root), metric_level="service"), verbose=False)
    mat, names = metric_matrix(prepared.data)

    t0 = time.perf_counter()
    notes = ""
    try:
        if algo == "pc":
            raw = _pc_graph(mat, names)
            adj = (raw != 0).astype(int)          # exactly as src/algorithms/pc.py
        elif algo == "lingam":
            from causallearn.search.FCMBased.lingam import DirectLiNGAM
            model = DirectLiNGAM(); model.fit(mat)
            raw = np.asarray(model.adjacency_matrix_)
            adj = (np.abs(raw) > 0).astype(int)   # exactly as src/algorithms/lingam.py
        elif algo == "baro":
            # BARO-style anomaly ranking (RCAEval/e2e/baro.py): robust z-score of each metric
            # after the injection time relative to before it; rank metrics by the maximum score.
            from sklearn.preprocessing import RobustScaler
            d = prepared.data
            before = d[d["time"] < prepared.inject_time]
            after = d[d["time"] >= prepared.inject_time]
            scores = []
            for col in names:
                a = before[col].to_numpy(dtype=float).reshape(-1, 1)
                b = after[col].to_numpy(dtype=float).reshape(-1, 1)
                z = RobustScaler().fit(a).transform(b)[:, 0] if len(a) and len(b) else np.array([0.0])
                scores.append(float(np.nanmax(z)) if np.isfinite(z).any() else 0.0)
            raw = np.array(scores)
            adj = np.zeros((0, 0), dtype=int)
        else:
            from src.algorithms.granger import _granger_adjacency
            adj = _granger_adjacency(prepared.data.drop(columns=["time"], errors="ignore"))
            raw = adj
    except Exception as exc:                       # same fallback as the original code
        raw = adj = np.zeros((len(names), len(names)), dtype=int)
        notes = f"{algo} failed: {exc}"
    discovery_s = time.perf_counter() - t0

    if algo == "baro":                             # no graph: one ranking by anomaly score
        fwd = rev = [names[i] for i in np.argsort(-raw, kind="stable")] if not notes else list(names)
    else:
        fwd = pagerank_ranks(adj, names)           # original thesis ranking
        rev = pagerank_ranks(adj.T, names)         # graph reversed before PageRank
    runtime = time.perf_counter() - t0

    np.savez_compressed(npath, raw=raw, adj=adj, names=np.array(names))
    payload = {
        "case_id": case_id, "split": split, "system": prepared.system,
        "root_service": prepared.root_service, "root_fault": prepared.root_fault,
        "algorithm": algo, "n_nodes": len(names),
        "discovery_seconds": discovery_s, "runtime_seconds": runtime,
        "ranked_services_forward": collapse_ranks_to_services(fwd),
        "ranked_services_reversed": collapse_ranks_to_services(rev),
        "notes": notes, "host": os.uname().nodename,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    tmp = jpath.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(jpath)                             # json last: marks the job complete
    return "written" + (" (fallback)" if notes else "")


# ------------------------------------------------------------------ Drive mirror
class Mirror:
    """
    Keep a copy of the output folder in Google Drive and restore from it.

    dest is either a mounted folder (Colab: /content/drive/MyDrive/...) or an
    rclone remote (Kaggle: gdrive:thesis_rerun/...). Graph files (.npz) are
    copied before their .json, because a .json marks a job as finished.
    """

    def __init__(self, dest: str | None, out: Path, every_s: float):
        self.dest, self.out, self.every, self.last = dest, out, every_s, 0.0
        self.remote = bool(dest) and re.match(r"^[A-Za-z0-9_.-]+:", dest) is not None and not os.path.isabs(dest)
        if self.remote and shutil.which("rclone") is None:
            sys.exit("--mirror is an rclone remote but rclone is not installed (see RERUN_GUIDE.md, Kaggle step)")

    def _rclone(self, src: str, dst: str, *extra: str) -> None:
        r = subprocess.run(["rclone", "copy", src, dst, "--exclude", "*.tmp", *extra],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(f"[mirror] rclone warning: {r.stderr.strip()[:300]}", flush=True)

    def restore(self) -> None:
        if not self.dest:
            return
        before = len(list(self.out.glob("*.json")))
        if self.remote:
            self._rclone(self.dest, str(self.out), "--ignore-existing")
        else:
            d = Path(self.dest)
            if d.exists():
                for f in sorted(d.iterdir(), key=lambda p: p.suffix != ".npz"):
                    if f.is_file() and not (self.out / f.name).exists():
                        shutil.copy2(f, self.out / f.name)
        print(f"[mirror] restored {len(list(self.out.glob('*.json'))) - before} finished jobs from {self.dest}", flush=True)

    def push(self, force: bool = False) -> None:
        if not self.dest or (not force and time.time() - self.last < self.every):
            return
        if self.remote:
            self._rclone(str(self.out), self.dest, "--include", "*.npz")
            self._rclone(str(self.out), self.dest)
        else:
            d = Path(self.dest); d.mkdir(parents=True, exist_ok=True)
            for f in sorted(self.out.iterdir(), key=lambda p: p.suffix != ".npz"):
                if not f.is_file() or f.suffix == ".tmp":
                    continue
                t = d / f.name
                if not t.exists() or t.stat().st_size != f.stat().st_size or f.suffix in (".log", ".txt"):
                    shutil.copy2(f, t)
        self.last = time.time()
        if force:
            print(f"[mirror] all results saved to {self.dest}", flush=True)


def cmd_run(args) -> None:
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    mirror = Mirror(args.mirror, out, args.sync_every)
    mirror.restore()
    shutil.copy2(args.shard, out / f"plan_{Path(args.shard).name}")
    val = {l.strip() for l in open(ROOT / "data/splits/combined_validation_ids.txt") if l.strip()}
    jobs = [tuple(l.rstrip("\n").split("\t")) for l in open(args.shard) if l.strip()]

    def done(c, a):
        stem = out / f"{c.replace('/', '__')}__{a}"
        return stem.with_suffix(".json").exists() and stem.with_suffix(".npz").exists()

    todo = [(c, a) for c, a in jobs if not done(c, a)]
    print(f"{len(jobs)} jobs in shard, {len(jobs) - len(todo)} already done, {len(todo)} to run "
          f"with {args.workers} workers", flush=True)
    log = open(out / f"progress_{Path(args.shard).stem}.log", "a")
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_job, c, a, args.re1, args.re2, str(out), "validation" if c in val else "test"): (c, a)
                for c, a in todo}
        for i, f in enumerate(as_completed(futs), 1):
            c, a = futs[f]
            try:
                status = f.result()
            except Exception as exc:
                status = f"ERROR {exc}"
            line = f"[{i}/{len(todo)}] {time.time()-t_start:7.0f}s  {c} {a}: {status}"
            print(line, flush=True); log.write(line + "\n"); log.flush()
            mirror.push()
    log.close()
    missing = [j for j in jobs if not done(*j)]
    print(f"Shard finished: {len(jobs) - len(missing)}/{len(jobs)} jobs complete.", flush=True)
    mirror.push(force=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan"); p.add_argument("--machines", nargs="+", required=True,
                                               help="name:cores[:RE1|RE2], e.g. kaggle:4:RE1 colab:2:RE2")
    r = sub.add_parser("run")
    r.add_argument("--shard", required=True)
    r.add_argument("--workers", type=int, default=os.cpu_count())
    r.add_argument("--out", default="results/raw_v2")
    r.add_argument("--re1", default="data/RE1")
    r.add_argument("--re2", default="data/RE2")
    r.add_argument("--mirror", default=None,
                   help="Drive copy: a mounted folder (Colab) or an rclone remote such as gdrive:thesis_rerun/kaggle")
    r.add_argument("--sync-every", type=float, default=120, help="seconds between Drive syncs (default 120)")
    a = ap.parse_args()
    cmd_plan(a) if a.cmd == "plan" else cmd_run(a)
