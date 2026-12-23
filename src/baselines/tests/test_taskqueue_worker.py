# Queue and worker tests: real subprocesses running tiny bash scripts, so process-group signalling is exercised; no Slurm or GPU needed.
from __future__ import annotations

import os
import stat
import sys
import threading
import time
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.slurm.taskqueue import Task, TaskQueue
from baselines.slurm.worker import Worker, worker_identity


def _script(tmp: Path, name: str, body: str) -> str:
    path = tmp / f"{name}.sh"
    path.write_text("#!/bin/bash\n" + body + "\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def _task(tmp: Path, name: str, body: str, *, resource="gpu", requires=None, marker="auto", **kw) -> Task:
    marker_path = str(tmp / f"{name}.marker") if marker == "auto" else marker
    if marker == "auto":
        body = f"{body}\ntouch {marker_path}"
    return Task(id=name, run_name=name, phase="t", resource=resource, script=_script(tmp, name, body), log=str(tmp / "logs" / f"{name}.log"),
                requires=requires, marker=marker_path, **kw)


def _worker(q: TaskQueue, resource="gpu", slots=("0",), **kw) -> Worker:
    defaults = dict(poll_s=0.05, heartbeat_s=0.05, idle_exit_s=1.0, log=lambda m: None)
    defaults.update(kw)
    return Worker(q, resource, list(slots), "local.test", **defaults)



def test_add_is_idempotent_and_files_a_finished_task_as_done(tmp_path):
    q = TaskQueue(str(tmp_path / "q"))
    t = _task(tmp_path, "a", "true")
    assert q.add(t) == "pending" and q.add(t) == "pending"
    assert q.counts()["pending"] == 1
    done = _task(tmp_path, "b", "true", marker=str(tmp_path / "b.marker"))
    Path(done.marker).write_text("x")
    assert q.add(done) == "done"
    q.claim("gpu", "w")
    assert q.add(t) == "running"  # re-running the enqueue never resets a task that has started


def test_claim_respects_priority_resource_and_requires(tmp_path):
    q = TaskQueue(str(tmp_path / "q"))
    gate = tmp_path / "export.done"
    q.add(_task(tmp_path, "late", "true", priority=5))
    q.add(_task(tmp_path, "early", "true", priority=1))
    q.add(_task(tmp_path, "cpu", "true", resource="cpu"))
    q.add(_task(tmp_path, "gated", "true", requires=str(gate), priority=0))
    assert q.claim("gpu", "w").id == "early"          # the gated task has the best priority but its export does not exist yet
    assert q.claim("gpu", "w").id == "late"
    assert q.claim("gpu", "w") is None
    assert q.claim("cpu", "w").id == "cpu"
    gate.write_text("x")
    assert q.claim("gpu", "w").id == "gated"


def test_two_claimers_never_get_the_same_task(tmp_path):
    q = TaskQueue(str(tmp_path / "q"))
    for i in range(20):
        q.add(_task(tmp_path, f"t{i:02d}", "true"))
    got: list[str] = []
    lock = threading.Lock()

    def grab(name):
        while True:
            t = TaskQueue(str(tmp_path / "q")).claim("gpu", name)
            if t is None:
                return
            with lock:
                got.append(t.id)

    threads = [threading.Thread(target=grab, args=(f"w{i}",)) for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(got) == [f"t{i:02d}" for i in range(20)]


def test_fail_backs_off_then_gives_up_and_retry_failed_resets(tmp_path):
    q = TaskQueue(str(tmp_path / "q"))
    q.add(_task(tmp_path, "a", "false", max_attempts=2))
    q.claim("gpu", "w", now=1000.0)
    assert q.fail("a", now=1000.0, backoff_s=60) == "pending"
    assert q.claim("gpu", "w", now=1001.0) is None
    assert q.claim("gpu", "w", now=1100.0).attempts == 1
    assert q.fail("a", now=1100.0) == "failed"
    assert q.counts()["failed"] == 1
    assert q.retry_failed() == 1 and q.load("pending", "a").attempts == 0


def test_stale_heartbeat_is_reclaimed_and_a_fresh_one_is_not(tmp_path):
    q = TaskQueue(str(tmp_path / "q"))
    q.add(_task(tmp_path, "a", "true"))
    q.add(_task(tmp_path, "b", "true"))
    q.claim("gpu", "w1", now=100.0)
    q.claim("gpu", "w2", now=100.0)
    q.heartbeat("a", "w1")
    info = q.heartbeat_info("b")
    assert info is not None
    reclaimed = q.reclaim_stale(lease_s=600, now=time.time() + 700)  # both are 700 s old...
    assert sorted(reclaimed) == ["a", "b"]
    q.claim("gpu", "w1")
    q.claim("gpu", "w2")
    q.heartbeat("a", "w1")
    assert q.reclaim_stale(lease_s=600, now=time.time() + 10) == []   # ...but nothing is stale 10 s after a heartbeat


def test_an_earlier_incarnation_of_a_requeued_job_is_reclaimed_at_once(tmp_path, monkeypatch):
    q = TaskQueue(str(tmp_path / "q"))
    q.add(_task(tmp_path, "a", "true"))
    q.claim("gpu", "4242.0")
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    assert worker_identity() == "4242.1"
    w = Worker(q, "gpu", ["0"], "4242.1", poll_s=0, log=lambda m: None)
    assert w._dead_incarnation("4242.0") and not w._dead_incarnation("4242.1") and not w._dead_incarnation("9999.0")
    assert q.reclaim_stale(lease_s=10**9, dead_worker=w._dead_incarnation) == ["a"]



def test_worker_runs_every_task_and_files_them_done(tmp_path):
    q = TaskQueue(str(tmp_path / "q"))
    for i in range(3):
        q.add(_task(tmp_path, f"t{i}", "sleep 0.05"))
    assert _worker(q).run() == 0
    assert q.counts() == {"pending": 0, "running": 0, "done": 3, "failed": 0}


def test_each_concurrent_task_gets_its_own_gpu(tmp_path):
    q = TaskQueue(str(tmp_path / "q"))
    for i in range(4):
        q.add(_task(tmp_path, f"t{i}", f'echo "$CUDA_VISIBLE_DEVICES" > {tmp_path}/gpu{i}.txt; sleep 0.4'))
    _worker(q, slots=("2", "5")).run()
    used = [(tmp_path / f"gpu{i}.txt").read_text().strip() for i in range(4)]
    assert set(used) == {"2", "5"} and used.count("2") == 2 and used.count("5") == 2
    assert q.counts()["done"] == 4


def test_a_cpu_worker_does_not_touch_gpu_tasks_and_does_not_set_cuda(tmp_path):
    q = TaskQueue(str(tmp_path / "q"))
    q.add(_task(tmp_path, "gpu_job", "true"))
    q.add(_task(tmp_path, "cpu_job", f'echo "[${{CUDA_VISIBLE_DEVICES-unset}}]" > {tmp_path}/cuda.txt', resource="cpu"))
    _worker(q, resource="cpu", slots=(None,)).run()
    assert q.counts()["done"] == 1 and q.counts()["pending"] == 1
    assert (tmp_path / "cuda.txt").read_text().strip() in ("[unset]", f"[{os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}]")


def test_a_failing_task_is_retried_then_marked_failed_without_blocking_the_others(tmp_path):
    q = TaskQueue(str(tmp_path / "q"))
    q.add(_task(tmp_path, "bad", "exit 3", marker=str(tmp_path / "bad.marker"), max_attempts=2))
    q.add(_task(tmp_path, "good", "true"))
    _worker(q, backoff_s=0.0).run()
    assert q.counts()["done"] == 1 and q.counts()["failed"] == 1 and q.load("failed", "bad").attempts == 2


def test_exit_zero_without_the_marker_counts_as_a_failure(tmp_path):
    q = TaskQueue(str(tmp_path / "q"))
    q.add(_task(tmp_path, "silent", "true", marker=str(tmp_path / "never.marker"), max_attempts=1))
    _worker(q, backoff_s=0.0).run()
    assert q.counts()["failed"] == 1 and q.counts()["done"] == 0


def test_a_task_waits_for_its_export_then_runs(tmp_path):
    q = TaskQueue(str(tmp_path / "q"))
    gate = tmp_path / "split.json"
    q.add(_task(tmp_path, "train", "true", requires=str(gate)))
    threading.Timer(0.5, lambda: gate.write_text("{}")).start()
    _worker(q, idle_exit_s=5.0).run()
    assert q.counts()["done"] == 1


def test_a_worker_gives_up_when_only_blocked_tasks_remain(tmp_path):
    q = TaskQueue(str(tmp_path / "q"))
    q.add(_task(tmp_path, "train", "true", requires=str(tmp_path / "never.json")))
    t0 = time.time()
    assert _worker(q, idle_exit_s=0.5).run() == 0
    assert q.counts()["pending"] == 1 and time.time() - t0 < 10


def test_stop_releases_running_tasks_without_counting_an_attempt_and_requeues(tmp_path):
    q = TaskQueue(str(tmp_path / "q"))
    q.add(_task(tmp_path, "long", "trap 'exit 143' TERM; sleep 60 & wait", marker=str(tmp_path / "long.marker")))
    q.add(_task(tmp_path, "next", "true"))
    flag = tmp_path / "requeued.txt"
    w = _worker(q, requeue_cmd=["bash", "-c", f"echo requeued > {flag}"], grace_s=3.0)
    threading.Timer(0.6, w.request_stop).start()
    assert w.run() == 0
    assert q.counts()["running"] == 0
    task = q.load("pending", "long")
    assert task.attempts == 0
    assert flag.read_text().strip() == "requeued"


def test_a_refused_requeue_is_logged_as_failed_with_the_reason(tmp_path):
    q = TaskQueue(str(tmp_path / "q"))
    q.add(_task(tmp_path, "long", "trap 'exit 143' TERM; sleep 60 & wait", marker=str(tmp_path / "long.marker")))
    lines: list[str] = []
    w = _worker(q, requeue_cmd=["bash", "-c", "echo 'Requested operation not supported' >&2; exit 1"], grace_s=3.0, log=lines.append)
    threading.Timer(0.6, w.request_stop).start()
    assert w.run() == 0
    failed = [m for m in lines if "requeue failed" in m]
    assert len(failed) == 1 and "exit 1" in failed[0] and "Requested operation not supported" in failed[0] and "slurm.refill" in failed[0]


def test_the_deadline_stops_claiming_then_terminates_running_tasks_before_it(tmp_path):
    q = TaskQueue(str(tmp_path / "q"))
    q.add(_task(tmp_path, "long", "sleep 60", marker=str(tmp_path / "long.marker")))
    q.add(_task(tmp_path, "after", "true", priority=9))
    start = time.time()
    w = _worker(q, deadline=start + 4.0, stop_claiming_before_s=1.0, kill_before_s=1.5, grace_s=2.0, slots=("0", "1"))
    w.run()
    elapsed = time.time() - start
    assert elapsed < 4.0 + 1.0
    assert q.counts()["running"] == 0 and q.counts()["failed"] == 0
    assert q.load("pending", "long").attempts == 0


def test_sigkill_after_the_grace_period_when_a_task_ignores_sigterm(tmp_path):
    q = TaskQueue(str(tmp_path / "q"))
    q.add(_task(tmp_path, "stubborn", "trap '' TERM; sleep 30", marker=str(tmp_path / "s.marker")))
    w = _worker(q, grace_s=0.8)
    threading.Timer(0.5, w.request_stop).start()
    t0 = time.time()
    w.run()
    assert time.time() - t0 < 10 and q.counts()["pending"] == 1 and q.load("pending", "stubborn").attempts == 0
