"""
Watchdog: keep run_baselines.py alive until all cases are complete.

Why: on a laptop the long Train Ticket cases often die mid-run (sleep, lid close,
Cursor shell teardown) with no Python traceback. This loop restarts the runner;
checkpointing skips finished cases so progress is never lost.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
PROGRESS = ROOT / "results" / "progress.log"
ALGOS = ("pc", "lingam", "granger")


def load_ids() -> list[str]:
    splits = ROOT / "data" / "splits"
    ids = []
    for name in ("validation_ids.txt", "test_ids.txt"):
        ids.extend(
            line.strip()
            for line in (splits / name).read_text(encoding="utf-8").splitlines()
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
        msg = f"[{stamp}] WATCHDOG round={round_id} complete={done}/{total}"
        print(msg, flush=True)
        PROGRESS.parent.mkdir(parents=True, exist_ok=True)
        with PROGRESS.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

        if done >= total:
            print("[WATCHDOG] all cases complete — exiting", flush=True)
            with PROGRESS.open("a", encoding="utf-8") as f:
                f.write(f"[{stamp}] WATCHDOG DONE {done}/{total}\n")
            break

        round_id += 1
        print(f"[WATCHDOG] launching run_baselines (remaining≈{total - done})", flush=True)
        proc = subprocess.run(
            [PYTHON, "-u", str(runner), "--progress-log", str(PROGRESS), "--raw-dir", str(RAW)],
            cwd=str(ROOT),
        )
        print(f"[WATCHDOG] runner exited code={proc.returncode}", flush=True)
        with PROGRESS.open("a", encoding="utf-8") as f:
            f.write(
                f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] "
                f"WATCHDOG runner_exit={proc.returncode}\n"
            )
        # Brief pause before relaunch to avoid tight crash loops
        time.sleep(5)


if __name__ == "__main__":
    main()
