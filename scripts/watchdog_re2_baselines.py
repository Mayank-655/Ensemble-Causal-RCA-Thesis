"""
Watchdog: keep RE2 baseline runner alive until all RE2 cases are complete.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
PROGRESS = ROOT / "results" / "progress_re2.log"
ALGOS = ("pc", "lingam", "granger")


def load_ids() -> list[str]:
    splits = ROOT / "data" / "splits"
    ids = []
    for name in ("re2_validation_ids.txt", "re2_test_ids.txt"):
        path = splits / name
        if not path.exists():
            return []
        ids.extend(
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    return sorted(set(ids))


def case_complete(case_id: str) -> bool:
    stem = case_id.replace("/", "__").replace("\\", "__")
    return all((RAW / f"{stem}__{a}.json").exists() for a in ALGOS)


def n_complete() -> tuple[int, int]:
    ids = load_ids()
    done = sum(1 for cid in ids if case_complete(cid))
    return done, len(ids)


def main() -> None:
    PYTHON = sys.executable
    runner = ROOT / "scripts" / "run_baselines.py"
    round_id = 0
    while True:
        done, total = n_complete()
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        msg = f"[{stamp}] WATCHDOG-RE2 round={round_id} complete={done}/{total}"
        print(msg, flush=True)
        PROGRESS.parent.mkdir(parents=True, exist_ok=True)
        with PROGRESS.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

        if total == 0:
            print("[WATCHDOG-RE2] no RE2 split files yet - waiting 30s", flush=True)
            time.sleep(30)
            continue

        if done >= total:
            print("[WATCHDOG-RE2] all RE2 cases complete - exiting", flush=True)
            with PROGRESS.open("a", encoding="utf-8") as f:
                f.write(f"[{stamp}] WATCHDOG-RE2 DONE {done}/{total}\n")
            break

        round_id += 1
        print(f"[WATCHDOG-RE2] launching run_baselines (remaining~{total - done})", flush=True)
        proc = subprocess.run(
            [
                PYTHON,
                "-u",
                str(runner),
                "--dataset",
                "re2",
                "--progress-log",
                str(PROGRESS),
                "--raw-dir",
                str(RAW),
            ],
            cwd=str(ROOT),
        )
        print(f"[WATCHDOG-RE2] runner exited code={proc.returncode}", flush=True)
        with PROGRESS.open("a", encoding="utf-8") as f:
            f.write(
                f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] "
                f"WATCHDOG-RE2 runner_exit={proc.returncode}\n"
            )
        time.sleep(5)


if __name__ == "__main__":
    main()
