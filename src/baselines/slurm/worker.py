from __future__ import annotations

# One task per GPU from the queue; on SIGUSR1/deadline it stops claiming, SIGTERMs tasks (trainers resume from checkpoints), releases them without a failed attempt, and requeues. Stdlib only.

import argparse
import os
import signal
import subprocess
import sys
import time
from typing import Callable, Optional

from baselines.slurm.taskqueue import Task, TaskQueue


def detect_gpus() -> list[str]:
    for var in ("CUDA_VISIBLE_DEVICES", "SLURM_JOB_GPUS", "GPU_DEVICE_ORDINAL"):
        value = os.environ.get(var, "").strip()
        if value:
            return [g.strip() for g in value.split(",") if g.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True, timeout=30, check=True)
        return [line.strip() for line in out.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def worker_identity() -> str:
    """'<jobid>.<restart count>' under Slurm (a requeued job has the same id and a higher restart count), else 'local.<pid>'."""
    job = os.environ.get("SLURM_JOB_ID")
    return f"{job}.{os.environ.get('SLURM_RESTART_COUNT', '0')}" if job else f"local.{os.getpid()}"


class Worker:
    def __init__(
        self, queue: TaskQueue, resource: str, slots: list[Optional[str]], worker_id: str, *, lease_s: float = 1200.0, poll_s: float = 5.0,
        heartbeat_s: float = 30.0, deadline: Optional[float] = None, stop_claiming_before_s: float = 600.0, kill_before_s: float = 180.0,
        grace_s: float = 120.0, idle_exit_s: float = 900.0, backoff_s: float = 120.0, requeue_cmd: Optional[list[str]] = None, cpus_per_slot: Optional[int] = None,
        log: Callable[[str], None] = lambda m: print(m, flush=True), clock: Callable[[], float] = time.time,
    ) -> None:
        self.queue, self.resource, self.slots, self.worker_id = queue, resource, slots, worker_id
        self.lease_s, self.poll_s, self.heartbeat_s = lease_s, poll_s, heartbeat_s
        self.deadline, self.stop_claiming_before_s, self.kill_before_s = deadline, stop_claiming_before_s, kill_before_s
        self.grace_s, self.idle_exit_s, self.backoff_s, self.requeue_cmd = grace_s, idle_exit_s, backoff_s, requeue_cmd
        self.cpus_per_slot, self.log, self.clock = cpus_per_slot, log, clock
        self.running: dict[str, tuple[subprocess.Popen, Optional[str], Task, float]] = {}
        self.stop_requested = False
        self._term_sent_at: Optional[float] = None
        self._last_hb = 0.0
        self._last_reclaim = 0.0


    def request_stop(self, *_: object) -> None:
        if not self.stop_requested:
            self.log(f"[worker {self.worker_id}] stop requested: no new tasks; running ones are released before the deadline")
        self.stop_requested = True

    def install_signal_handlers(self) -> None:
        for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, self.request_stop)


    def _dead_incarnation(self, other: str) -> bool:
        """A task owned by '<this job id>.<other restart count>' belongs to an earlier life of this same requeued job."""
        mine_job, _, mine_restart = self.worker_id.partition(".")
        job, _, restart = other.partition(".")
        return mine_job != "local" and job == mine_job and restart != mine_restart

    def _claiming_allowed(self, now: float) -> bool:
        if self.stop_requested:
            return False
        return self.deadline is None or now < self.deadline - self.stop_claiming_before_s

    def _free_slot(self) -> Optional[str]:
        used = {slot for _, slot, _, _ in self.running.values()}
        for slot in self.slots:
            if slot not in used:
                return slot if slot is not None else "-"
        return None

    def _env(self, slot: str) -> dict[str, str]:
        env = dict(os.environ)
        if self.resource == "gpu" and slot != "-":
            env["CUDA_VISIBLE_DEVICES"] = slot
        if self.cpus_per_slot:
            env["OMP_NUM_THREADS"] = str(self.cpus_per_slot)
        env["EQFSA_TASK_SLOT"] = slot
        return env

    def _start(self, task: Task, slot: str) -> None:
        os.makedirs(os.path.dirname(task.log) or ".", exist_ok=True)
        log = open(task.log, "a")
        log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start {task.run_name} attempt {task.attempts + 1} worker {self.worker_id} slot {slot} =====\n")
        log.flush()
        proc = subprocess.Popen(["bash", task.script], stdout=log, stderr=subprocess.STDOUT, env=self._env(slot), start_new_session=True)
        log.close()
        self.running[task.id] = (proc, slot, task, self.clock())
        self.log(f"[worker {self.worker_id}] started {task.run_name} on slot {slot} (pid {proc.pid})")

    def _signal_group(self, proc: subprocess.Popen, sig: int) -> None:
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def _reap(self) -> None:
        for task_id, (proc, slot, task, start) in list(self.running.items()):
            code = proc.poll()
            if code is None:
                continue
            del self.running[task_id]
            finished = bool(task.marker and os.path.exists(task.marker)) if task.marker else code == 0
            if code == 0 and finished:
                self.queue.finish(task_id)
                self.log(f"[worker {self.worker_id}] done {task.run_name} ({self.clock() - start:.0f}s)")
            elif self._term_sent_at is not None:
                self.queue.release(task_id)  # we stopped it ourselves: not the task's fault
                self.log(f"[worker {self.worker_id}] released {task.run_name} (stopped at the deadline, exit {code})")
            else:
                new_state = self.queue.fail(task_id, now=self.clock(), backoff_s=self.backoff_s)
                self.log(f"[worker {self.worker_id}] FAILED {task.run_name} exit {code} -> {new_state}; log: {task.log}")

    def _heartbeats(self, now: float) -> None:
        if now - self._last_hb >= self.heartbeat_s:
            for task_id in self.running:
                self.queue.heartbeat(task_id, self.worker_id)
            self._last_hb = now


    def run(self) -> int:
        idle_since: Optional[float] = None
        back = self.queue.reclaim_stale(self.lease_s, self.clock(), self._dead_incarnation)
        if back:
            self.log(f"[worker {self.worker_id}] reclaimed {len(back)} task(s) from dead workers: {', '.join(back[:5])}")
        while True:
            now = self.clock()
            self._reap()
            self._heartbeats(now)
            if now - self._last_reclaim > self.lease_s / 4:
                self._last_reclaim = now
                for tid in self.queue.reclaim_stale(self.lease_s, now, self._dead_incarnation):
                    self.log(f"[worker {self.worker_id}] reclaimed stale task {tid}")

            if self.deadline is not None and now >= self.deadline - self.kill_before_s:
                self.stop_requested = True
            if self.stop_requested and self.running:
                kill_at = (self.deadline - self.kill_before_s) if self.deadline is not None else now
                if now >= kill_at and self._term_sent_at is None:
                    self._term_sent_at = now
                    for proc, _, task, _ in self.running.values():
                        self.log(f"[worker {self.worker_id}] SIGTERM -> {task.run_name}")
                        self._signal_group(proc, signal.SIGTERM)
                elif self._term_sent_at is not None and now - self._term_sent_at >= self.grace_s:
                    for proc, _, task, _ in self.running.values():
                        self.log(f"[worker {self.worker_id}] SIGKILL -> {task.run_name}")
                        self._signal_group(proc, signal.SIGKILL)

            if self._claiming_allowed(now):
                while True:
                    slot = self._free_slot()
                    if slot is None:
                        break
                    task = self.queue.claim(self.resource, self.worker_id, now)
                    if task is None:
                        break
                    self._start(task, slot)
                    idle_since = None

            if not self.running:
                remaining = self.queue.pending_count(self.resource)
                if self.stop_requested or (self.deadline is not None and not self._claiming_allowed(now)):
                    return self._finish(remaining)
                if remaining == 0:
                    self.log(f"[worker {self.worker_id}] queue empty for resource {self.resource}; exiting")
                    return 0
                idle_since = idle_since if idle_since is not None else now
                if now - idle_since >= self.idle_exit_s:
                    self.log(f"[worker {self.worker_id}] {remaining} task(s) still blocked after {self.idle_exit_s:.0f}s (waiting on exports or in back-off); exiting")
                    return 0
            if self.poll_s:
                time.sleep(self.poll_s)

    def _finish(self, remaining: int) -> int:
        counts = self.queue.counts()
        self.log(f"[worker {self.worker_id}] stopping; queue now {counts}")
        if remaining and self.requeue_cmd:
            self.log(f"[worker {self.worker_id}] {remaining} task(s) left: {' '.join(self.requeue_cmd)}")
            try:
                done = subprocess.run(self.requeue_cmd, capture_output=True, text=True, timeout=120)
                if done.returncode != 0:
                    raise subprocess.SubprocessError(f"exit {done.returncode}: {(done.stderr or done.stdout).strip()}")
            except (OSError, subprocess.SubprocessError) as exc:
                self.log(f"[worker {self.worker_id}] requeue failed ({exc}); use slurm.refill to resubmit")
        return 0


def _slurm_deadline() -> Optional[float]:
    value = os.environ.get("SLURM_JOB_END_TIME")
    if value and value.isdigit():
        return float(value)
    job = os.environ.get("SLURM_JOB_ID")
    if job:
        try:
            out = subprocess.run(["scontrol", "show", "job", job, "-o"], capture_output=True, text=True, timeout=30).stdout
            for token in out.split():
                if token.startswith("EndTime="):
                    return time.mktime(time.strptime(token.split("=", 1)[1], "%Y-%m-%dT%H:%M:%S"))
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Work through the task queue inside this Slurm allocation.")
    p.add_argument("--queue", required=True, help="queue directory written by slurm.campaign --queue-dir")
    p.add_argument("--resource", choices=("gpu", "cpu"), default="gpu")
    p.add_argument("--slots", type=int, default=None, help="concurrent tasks (default: one per GPU for gpu workers, 1 for cpu workers)")
    p.add_argument("--cpus-per-slot", type=int, default=None, help="OMP_NUM_THREADS for each task (default: allocation CPUs / slots)")
    p.add_argument("--lease-minutes", type=float, default=20.0, help="a running task with no heartbeat for this long is taken back")
    p.add_argument("--deadline-epoch", type=float, default=None, help="allocation end time (default: from Slurm)")
    p.add_argument("--stop-claiming-minutes", type=float, default=10.0, help="stop starting tasks this long before the deadline")
    p.add_argument("--kill-minutes", type=float, default=3.0, help="SIGTERM the running tasks this long before the deadline")
    p.add_argument("--grace-seconds", type=float, default=120.0, help="seconds between SIGTERM and SIGKILL")
    p.add_argument("--idle-exit-minutes", type=float, default=15.0, help="exit when only blocked tasks remain for this long")
    p.add_argument("--requeue", action="store_true", help="when stopping with work left, run 'scontrol requeue $SLURM_JOB_ID'")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    queue = TaskQueue(a.queue)
    gpus = detect_gpus() if a.resource == "gpu" else []
    if a.resource == "gpu" and not gpus:
        print("[worker] no GPU visible (CUDA_VISIBLE_DEVICES empty and nvidia-smi found none)", file=sys.stderr)
        return 2
    n_slots = a.slots or (len(gpus) if a.resource == "gpu" else 1)
    slots: list[Optional[str]] = [gpus[i % len(gpus)] if gpus else None for i in range(n_slots)]
    if a.resource == "gpu" and n_slots > len(gpus):
        print(f"[worker] --slots {n_slots} is more than the {len(gpus)} visible GPU(s); the tasks would share a GPU", file=sys.stderr)
        return 2
    allocation_cpus = int(os.environ.get("SLURM_CPUS_ON_NODE", os.cpu_count() or 1))
    requeue_cmd = ["scontrol", "requeue", os.environ["SLURM_JOB_ID"]] if a.requeue and os.environ.get("SLURM_JOB_ID") else None
    worker = Worker(
        queue, a.resource, slots, worker_identity(), lease_s=a.lease_minutes * 60, deadline=a.deadline_epoch or _slurm_deadline(),
        stop_claiming_before_s=a.stop_claiming_minutes * 60, kill_before_s=a.kill_minutes * 60, grace_s=a.grace_seconds,
        idle_exit_s=a.idle_exit_minutes * 60, requeue_cmd=requeue_cmd, cpus_per_slot=a.cpus_per_slot or max(1, allocation_cpus // n_slots),
    )
    worker.install_signal_handlers()
    print(f"[worker {worker.worker_id}] resource={a.resource} slots={slots} queue={queue.counts()}", flush=True)
    return worker.run()


if __name__ == "__main__":
    raise SystemExit(main())
