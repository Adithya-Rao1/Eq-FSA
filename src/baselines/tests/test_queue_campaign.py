# Queue mode of slurm/campaign.py, worker scripts, refill and status; a fake `apptainer` on PATH lets a rendered task run through a real worker.
from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.slurm import campaign, refill, taskqueue
from baselines.slurm.taskqueue import TaskQueue
from baselines.slurm.worker import Worker

SCRATCH = "/s"


def _queue_run(tmp_path, *extra):
    out, qdir = tmp_path / "camp", tmp_path / "q"
    code = campaign.main(["--out-dir", str(out), "--scratch-root", SCRATCH, "--queue-dir", str(qdir), *extra])
    assert code == 0
    return out, TaskQueue(str(qdir))


def _tasks(q, state="pending"):
    return [q.load(state, i) for i in q.ids(state)]


def test_queue_mode_writes_tasks_with_resources_markers_and_requirements(tmp_path):
    out, q = _queue_run(tmp_path, "--phase", "phase2_train_ani1x", "--models", "schnet", "mace", "--seeds", "0", "1")
    tasks = _tasks(q)
    assert len(tasks) == 4 and {t.resource for t in tasks} == {"gpu"}
    t = next(t for t in tasks if t.meta["model"] == "mace" and t.meta["seed"] == 1)
    assert t.marker == f"{SCRATCH}/runs/phase2_train_ani1x/mace_ani1x_ani1x_group_n100000_s1/metrics.json"
    assert t.requires == f"{SCRATCH}/exports/ani1x_ani1x_group_n100000/split.json"
    text = Path(t.script).read_text()
    assert "srun" not in text and 'CONTAINER_BIN="$(command -v apptainer' in text and '"$CONTAINER_BIN" exec --nv' in text
    assert 'OMP_NUM_THREADS="${OMP_NUM_THREADS:-' in text and "baselines.trainers.mace_wrapper" in text
    assert not list((out / "phase2_train_ani1x").glob("*.sbatch")) if (out / "phase2_train_ani1x").exists() else True


def test_exports_are_cpu_tasks_first_in_priority_and_have_no_requirement(tmp_path):
    _, q = _queue_run(tmp_path, "--phase", "phase1_export", "--datasets", "rmd17", "qm9")
    tasks = _tasks(q)
    assert len(tasks) == 11 and all(t.resource == "cpu" and t.requires is None and t.priority == 0 for t in tasks)
    assert all(t.marker.endswith("/split.json") for t in tasks)


def test_priority_runs_cheap_datasets_first_and_every_model_of_a_seed_before_the_next_seed(tmp_path):
    jobs = campaign.expand_phase("phase2_train_calibration", datasets=("qm9", "rmd17", "md22"), seeds=(0, 1))
    ranked = sorted(jobs, key=campaign.task_priority)
    assert ranked[0].family == "rmd17" and ranked[-1].family == "md22"
    rmd17 = [j for j in ranked if j.family == "rmd17"]
    assert all(j.seed == 0 for j in rmd17[: len(rmd17) // 2]) and all(j.seed == 1 for j in rmd17[len(rmd17) // 2:])
    assert campaign.task_priority(campaign.expand_phase("phase1_export")[0]) < min(campaign.task_priority(j) for j in jobs)


def test_e4_heads_rank_after_exports_tuning_and_classical_and_before_every_e1_training_job():
    heads = campaign.expand_phase("phase4_e4_heads", (0, 4))
    assert heads and all(campaign.task_priority(h) == campaign.addons.E4_PRIORITY + h.seed for h in heads)
    e1 = campaign.expand_phase("phase2_train_calibration", datasets=("rmd17",), seeds=(0,))
    assert max(campaign.task_priority(h) for h in heads) < min(campaign.task_priority(j) for j in e1)
    assert min(campaign.task_priority(h) for h in heads) > max(campaign.task_priority(j) for j in campaign.expand_phase("phase3_classical"))


def test_rerunning_adds_nothing_and_a_finished_marker_files_the_task_as_done(tmp_path):
    scratch = tmp_path / "scratch"
    args = ["--phase", "phase1_export", "--datasets", "qm9", "--scratch-root", str(scratch)]
    out, qdir = tmp_path / "camp", tmp_path / "q"
    assert campaign.main(["--out-dir", str(out), "--queue-dir", str(qdir), *args]) == 0
    q = TaskQueue(str(qdir))
    assert q.counts()["pending"] == 1
    marker = Path(_tasks(q)[0].marker)
    marker.parent.mkdir(parents=True)
    marker.write_text("{}")
    assert campaign.main(["--out-dir", str(out), "--queue-dir", str(qdir), *args]) == 0
    assert q.counts() == {"pending": 1, "running": 0, "done": 0, "failed": 0}
    assert q.claim("cpu", "w") is None and q.counts()["done"] == 1


def test_worker_scripts_fit_the_gpu_v100s_qos(tmp_path):
    out, _ = _queue_run(tmp_path, "--phase", "phase2_train_ani1x", "--gpu-partition", "gpu_v100s", "--models", "schnet")
    scripts = sorted((out / "workers").glob("eqfsa_worker_gpu_*.sbatch"))
    assert len(scripts) == 4
    text = scripts[0].read_text()
    assert "#SBATCH --partition=gpu_v100s" in text and "#SBATCH --gres=gpu:2" in text      # 4 x 2 = the 8 GPUs a user may hold
    assert "#SBATCH --cpus-per-task=12" in text                                            # 6 per GPU keeps 8 GPUs inside 48 CPUs
    assert "#SBATCH --mem=80G" in text and "#SBATCH --time=5-00:00:00" in text
    assert "#SBATCH --signal=B:USR1@600" in text and "#SBATCH --requeue" in text and "#SBATCH --open-mode=append" in text
    assert "baselines.slurm.worker --queue" in text and "--resource gpu" in text and "--requeue" in text
    assert "kill -USR1" in text                    # --signal=B: reaches the batch shell, which forwards it to the worker
    total_gpus = sum(int(__import__("re").search(r"--gres=gpu:(\d+)", p.read_text()).group(1)) for p in scripts)
    assert total_gpus == 8


def test_worker_options_are_configurable_and_requeue_can_be_turned_off(tmp_path):
    out, _ = _queue_run(tmp_path, "--phase", "phase2_train_ani1x", "--gpu-partition", "gpu_a100", "--workers", "2", "--worker-gpus", "4",
                        "--worker-cpus-per-gpu", "8", "--worker-mem-per-gpu", "20G", "--worker-time", "1-00:00:00", "--no-requeue", "--models", "schnet")
    scripts = sorted((out / "workers").glob("eqfsa_worker_gpu_*.sbatch"))
    assert len(scripts) == 2
    text = scripts[0].read_text()
    assert "--gres=gpu:4" in text and "--cpus-per-task=32" in text and "--mem=80G" in text and "--time=1-00:00:00" in text
    assert "#SBATCH --requeue" not in text and "--resource gpu --requeue" not in text


def test_the_submit_script_submits_only_the_workers(tmp_path):
    out, _ = _queue_run(tmp_path, "--phase", "phase2_train_ani1x", "--gpu-partition", "gpu_v100s", "--models", "schnet")
    submit = (out / "submit_workers_phase2_train_ani1x.sh").read_text()
    assert submit.count("sbatch --parsable") == 4 and "taskqueue --queue" in submit


def test_cpu_phase_gets_cpu_workers_on_the_cpu_partition(tmp_path):
    out, _ = _queue_run(tmp_path, "--phase", "phase1_export", "--datasets", "qm9", "--cpu-partition", "tiny")
    scripts = list((out / "workers").glob("eqfsa_worker_cpu_*.sbatch"))
    assert len(scripts) == 2 and "#SBATCH --partition=tiny" in scripts[0].read_text() and "--resource cpu" in scripts[0].read_text()
    assert "--gres" not in scripts[0].read_text()


def test_a_rendered_task_runs_through_a_real_worker_with_a_fake_container(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    fake = tmp_path / "bin"
    fake.mkdir()
    exe = fake / "apptainer"
    exe.write_text('#!/bin/bash\n# fake container runtime: the export step "finishes" by writing split.json into --out-dir\n'
                   'prev=""; for a in "$@"; do [[ "$prev" == "--out-dir" ]] && { mkdir -p "$a"; echo "{}" > "$a/split.json"; }; prev="$a"; done\n'
                   'echo "fake apptainer $*" >> "$FAKE_LOG"\n')
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "fake.log"))
    qdir = tmp_path / "q"
    assert campaign.main(["--phase", "phase1_export", "--datasets", "qm9", "--scratch-root", str(scratch), "--out-dir", str(tmp_path / "camp"),
                          "--queue-dir", str(qdir)]) == 0
    q = TaskQueue(str(qdir))
    Worker(q, "cpu", [None], "local.t", poll_s=0.05, heartbeat_s=0.05, idle_exit_s=1.0, log=lambda m: None).run()
    assert q.counts() == {"pending": 0, "running": 0, "done": 1, "failed": 0}
    assert (scratch / "exports" / "qm9_gilmer_110k_10k_rest" / "split.json").exists()
    assert "baselines.export.export_splits" in (tmp_path / "fake.log").read_text()



def _worker_script(path: Path, partition: str) -> str:
    path.write_text(f"#!/bin/bash\n#SBATCH --job-name={path.stem}\n#SBATCH --partition={partition}\n")
    return str(path)


def test_refill_submits_only_the_missing_slots_up_to_the_limit(tmp_path):
    q = TaskQueue(str(tmp_path / "q"))
    q.add(taskqueue.Task(id="t", run_name="t", phase="p", resource="gpu", script="s", log="l"))
    wdir = tmp_path / "w"
    wdir.mkdir()
    scripts = [_worker_script(wdir / f"eqfsa_worker_gpu_gpu_v100s_{i}.sbatch", "gpu_v100s") for i in range(4)]
    calls = []

    live = ["eqfsa_worker_gpu_gpu_v100s_0|gpu_v100s", "eqfsa_worker_gpu_gpu_v100s_1|gpu_v100s"]

    def run(cmd):
        calls.append(cmd)
        return "\n".join(live) + "\n" if cmd[0] == "squeue" else "1\n"

    n = refill.refill_once(q, scripts, {"gpu_v100s": 4}, run=run, user="me", log=lambda m: None)
    submitted = [c[-1] for c in calls if c[0] == "sbatch"]
    assert n == 2 and sorted(os.path.basename(s) for s in submitted) == ["eqfsa_worker_gpu_gpu_v100s_2.sbatch", "eqfsa_worker_gpu_gpu_v100s_3.sbatch"]
    # an unrelated job of the same user in the partition (a smoke test, an interactive shell) also counts toward the limit: 3 live -> only 1 slot left
    calls.clear()
    live.append("smoke_test|gpu_v100s")
    n = refill.refill_once(q, scripts[2:], {"gpu_v100s": 4}, run=run, user="me", log=lambda m: None)
    assert n == 1 and [os.path.basename(c[-1]) for c in calls if c[0] == "sbatch"] == ["eqfsa_worker_gpu_gpu_v100s_2.sbatch"]


def test_refill_submits_nothing_when_the_resource_has_no_pending_tasks(tmp_path):
    q = TaskQueue(str(tmp_path / "q"))
    q.add(taskqueue.Task(id="t", run_name="t", phase="p", resource="cpu", script="s", log="l"))
    script = _worker_script(tmp_path / "eqfsa_worker_gpu_gpu_v100s_0.sbatch", "gpu_v100s")
    assert refill.refill_once(q, [script], {"gpu_v100s": 4}, run=lambda c: "", user="me", log=lambda m: None) == 0


def test_status_text_lists_running_and_failed_tasks(tmp_path):
    q = TaskQueue(str(tmp_path / "q"))
    q.add(taskqueue.Task(id="a", run_name="a", phase="p", resource="gpu", script="s", log="l"))
    q.add(taskqueue.Task(id="b", run_name="b", phase="p", resource="gpu", script="s", log="lb", max_attempts=1))
    q.claim("gpu", "123.0")
    q.claim("gpu", "123.0")
    q.fail("b")
    text = taskqueue.status_text(q)
    assert "running=1" in text and "failed=1" in text and "heartbeat" in text and "FAILED  b" in text and "123.0" in text
    assert taskqueue.main(["--queue", str(tmp_path / "q"), "retry-failed"]) == 0 and q.counts()["failed"] == 0
