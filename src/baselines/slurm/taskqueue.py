from __future__ import annotations

# File-based task queue on the shared filesystem: moves are atomic os.rename, stale heartbeats are reclaimed. Stdlib only (runs outside the container).

import json
import os
import socket
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

STATES = ("pending", "running", "done", "failed")


@dataclass
class Task:
    id: str
    run_name: str
    phase: str
    resource: str
    script: str                        # bash script that performs the whole task and is safe to re-run (trainers resume, finished work is skipped)
    log: str
    requires: Optional[str] = None
    marker: Optional[str] = None
    priority: int = 0
    attempts: int = 0                  # failed attempts so far (preemptions by walltime or lost nodes do not count)
    max_attempts: int = 3
    not_before: float = 0.0            # epoch seconds; set after a failure so a broken task does not spin
    meta: dict = field(default_factory=dict)
    requires_all: list = field(default_factory=list)  # every listed file must exist before the task is claimed (group post-steps)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1, sort_keys=True)

    @staticmethod
    def from_json(text: str) -> "Task":
        return Task(**json.loads(text))


def _write_atomic(path: str, text: str) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class TaskQueue:
    def __init__(self, root: str) -> None:
        self.root = root.rstrip("/")
        for name in (*STATES, "hb"):
            os.makedirs(self._dir(name), exist_ok=True)

    def _dir(self, name: str) -> str:
        return os.path.join(self.root, name)

    def _path(self, state: str, task_id: str) -> str:
        return os.path.join(self._dir(state), f"{task_id}.json")

    def _hb(self, task_id: str) -> str:
        return os.path.join(self._dir("hb"), f"{task_id}.json")


    def ids(self, state: str) -> list[str]:
        return sorted(n[:-5] for n in os.listdir(self._dir(state)) if n.endswith(".json") and ".tmp." not in n)

    def load(self, state: str, task_id: str) -> Task:
        with open(self._path(state, task_id)) as f:
            return Task.from_json(f.read())

    def counts(self) -> dict[str, int]:
        return {s: len(self.ids(s)) for s in STATES}

    def find(self, task_id: str) -> Optional[str]:
        return next((s for s in STATES if os.path.exists(self._path(s, task_id))), None)


    def add(self, task: Task) -> str:
        """A task already in the queue keeps its state; one whose marker exists goes straight to done."""
        existing = self.find(task.id)
        if existing:
            return existing
        state = "done" if task.marker and os.path.exists(task.marker) else "pending"
        _write_atomic(self._path(state, task.id), task.to_json())
        return state


    def claim(self, resource: str, worker_id: str, now: Optional[float] = None,
              accept: Callable[[Task], bool] = lambda t: True) -> Optional[Task]:
        now = time.time() if now is None else now
        candidates = []
        for task_id in self.ids("pending"):
            try:
                task = self.load("pending", task_id)
            except (FileNotFoundError, json.JSONDecodeError):
                continue  # taken by another worker or being written
            candidates.append(task)
        for task in sorted(candidates, key=lambda t: (t.priority, t.id)):
            if task.resource != resource or task.not_before > now:
                continue
            if task.marker and os.path.exists(task.marker):
                self._move(task.id, "pending", "done")
                continue
            if task.requires and not os.path.exists(task.requires):
                continue
            if any(not os.path.exists(p) for p in task.requires_all):
                continue
            if not accept(task):
                continue
            try:
                os.rename(self._path("pending", task.id), self._path("running", task.id))
            except FileNotFoundError:
                continue
            self.heartbeat(task.id, worker_id)
            return task
        return None

    def pending_count(self, resource: str) -> int:
        n = 0
        for task_id in self.ids("pending"):
            try:
                t = self.load("pending", task_id)
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            if t.resource == resource and not (t.marker and os.path.exists(t.marker)):
                n += 1
        return n


    def heartbeat(self, task_id: str, worker_id: str) -> None:
        _write_atomic(self._hb(task_id), json.dumps({"worker": worker_id, "host": socket.gethostname(), "time": time.time()}))

    def heartbeat_info(self, task_id: str) -> Optional[dict]:
        try:
            with open(self._hb(task_id)) as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def _move(self, task_id: str, src: str, dst: str, update: Optional[Callable[[Task], None]] = None) -> bool:
        try:
            task = self.load(src, task_id)
        except FileNotFoundError:
            return False
        if update:
            update(task)
        _write_atomic(self._path(dst, task_id), task.to_json())
        try:
            os.remove(self._path(src, task_id))
        except FileNotFoundError:
            pass
        try:
            os.remove(self._hb(task_id))
        except FileNotFoundError:
            pass
        return True

    def finish(self, task_id: str) -> bool:
        return self._move(task_id, "running", "done")

    def fail(self, task_id: str, now: Optional[float] = None, backoff_s: float = 120.0) -> str:
        now = time.time() if now is None else now
        try:
            task = self.load("running", task_id)
        except FileNotFoundError:
            return "gone"
        task.attempts += 1
        task.not_before = now + backoff_s * task.attempts
        dst = "failed" if task.attempts >= task.max_attempts else "pending"
        _write_atomic(self._path(dst, task_id), task.to_json())
        for path in (self._path("running", task_id), self._hb(task_id)):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
        return dst

    def release(self, task_id: str) -> bool:
        """Give a running task back without counting an attempt (the worker was stopped by walltime or a signal)."""
        return self._move(task_id, "running", "pending")

    def retry_failed(self) -> int:
        n = 0
        for task_id in self.ids("failed"):
            def reset(t: Task) -> None:
                t.attempts, t.not_before = 0, 0.0
            n += self._move(task_id, "failed", "pending", reset)
        return n


    def reclaim_stale(self, lease_s: float, now: Optional[float] = None, dead_worker: Callable[[str], bool] = lambda w: False) -> list[str]:
        """Return running tasks to pending when their heartbeat is older than lease_s or dead_worker(owner) is true; no heartbeat falls back to file age."""
        now = time.time() if now is None else now
        reclaimed = []
        for task_id in self.ids("running"):
            info = self.heartbeat_info(task_id)
            if info is not None:
                age, owner = now - float(info.get("time", 0)), str(info.get("worker", ""))
            else:
                try:
                    age, owner = now - os.stat(self._path("running", task_id)).st_mtime, ""
                except FileNotFoundError:
                    continue
            if age > lease_s or (owner and dead_worker(owner)):
                if self._move(task_id, "running", "pending"):
                    reclaimed.append(task_id)
        return reclaimed


def status_text(queue: TaskQueue, now: Optional[float] = None) -> str:
    now = time.time() if now is None else now
    counts = queue.counts()
    lines = ["queue " + queue.root + ": " + ", ".join(f"{k}={v}" for k, v in counts.items())]
    for task_id in queue.ids("running"):
        info = queue.heartbeat_info(task_id)
        age = f"{now - float(info['time']):.0f}s ago on {info.get('host', '?')} ({info.get('worker', '?')})" if info else "no heartbeat"
        lines.append(f"  running {task_id}: heartbeat {age}")
    for task_id in queue.ids("failed"):
        t = queue.load("failed", task_id)
        lines.append(f"  FAILED  {task_id}: {t.attempts} attempt(s); log {t.log}")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    import argparse
    p = argparse.ArgumentParser(description="Inspect or repair a task queue.")
    p.add_argument("--queue", required=True)
    p.add_argument("action", choices=("status", "retry-failed", "reclaim"))
    p.add_argument("--lease-minutes", type=float, default=20.0, help="reclaim: running tasks without a heartbeat for this long go back to pending")
    a = p.parse_args(argv)
    queue = TaskQueue(a.queue)
    if a.action == "status":
        print(status_text(queue))
    elif a.action == "retry-failed":
        print(f"{queue.retry_failed()} failed task(s) moved back to pending")
    else:
        print(f"reclaimed: {queue.reclaim_stale(a.lease_minutes * 60) or 'nothing'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
