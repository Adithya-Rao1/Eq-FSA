from __future__ import annotations

# Resubmits worker allocations while tasks remain, for sites where `scontrol requeue` is refused (a running worker cannot submit its successor under the job limit). Stdlib only.

import argparse
import glob
import os
import re
import subprocess
import sys
import time
from typing import Callable, Optional

from baselines.slurm.taskqueue import TaskQueue

Runner = Callable[[list[str]], str]


def _run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=True).stdout


def script_partition(path: str) -> Optional[str]:
    with open(path) as f:
        match = re.search(r"^#SBATCH --partition=(\S+)", f.read(), re.M)
    return match.group(1) if match else None


def script_resource(path: str) -> str:
    return "gpu" if "_gpu_" in os.path.basename(path) else "cpu"


def refill_once(queue: TaskQueue, worker_scripts: list[str], max_submitted: dict[str, int], run: Runner = _run, user: Optional[str] = None,
                log: Callable[[str], None] = print) -> int:
    """Submit worker scripts up to the per-partition limit, only for resources with pending tasks; the limit counts all of the user's jobs, not just workers."""
    user = user or os.environ.get("USER", "")
    out = run(["squeue", "-h", "-u", user, "-o", "%j|%P"])
    workers_live: dict[str, list[str]] = {}
    total_live: dict[str, int] = {}
    for line in out.splitlines():
        name, _, partition = line.partition("|")
        partition = partition.strip()
        total_live[partition] = total_live.get(partition, 0) + 1
        if name.startswith("eqfsa_worker_"):
            workers_live.setdefault(partition, []).append(name.strip())
    submitted = 0
    for path in sorted(worker_scripts):
        partition, name = script_partition(path), os.path.splitext(os.path.basename(path))[0]
        if partition is None or name in workers_live.get(partition, []):
            continue
        if queue.pending_count(script_resource(path)) == 0:
            continue
        if total_live.get(partition, 0) >= max_submitted.get(partition, 4):
            continue
        run(["sbatch", "--parsable", path])
        total_live[partition] = total_live.get(partition, 0) + 1
        submitted += 1
        log(f"[refill] submitted {name} on {partition}")
    return submitted


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Resubmit worker allocations while the queue still has pending tasks (use when `scontrol requeue` is refused).")
    p.add_argument("--queue", required=True)
    p.add_argument("--workers-dir", required=True, help="the <out-dir>/workers directory written by slurm.campaign --queue-dir")
    p.add_argument("--max-submitted", type=int, default=4, help="per-partition limit of running + pending jobs (gpu_v100s: 4)")
    p.add_argument("--interval-minutes", type=float, default=10.0)
    p.add_argument("--once", action="store_true")
    a = p.parse_args(argv)
    queue = TaskQueue(a.queue)
    scripts = glob.glob(os.path.join(a.workers_dir, "*.sbatch"))
    if not scripts:
        print(f"[refill] no worker scripts in {a.workers_dir}", file=sys.stderr)
        return 2
    limits = {part: a.max_submitted for part in {script_partition(s) for s in scripts} if part}
    while True:
        refill_once(queue, scripts, limits)
        counts = queue.counts()
        if a.once or counts["pending"] + counts["running"] == 0:
            print(f"[refill] queue {counts}; stopping")
            return 0
        time.sleep(a.interval_minutes * 60)


if __name__ == "__main__":
    raise SystemExit(main())
