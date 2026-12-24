"""Campaign phases of the E2 experiments (and the deferred E3 and E5): registry tasks as Jobs, their queue tasks, commands and output checks."""
from __future__ import annotations

import json
import os
from functools import lru_cache

from baselines.slurm import standalone, addons
from baselines.slurm.launch import EXPORT_IMAGE, all_specs, q, train_commands

EXPORT_PHASE = "phase5_e2_export"
EXPORT_MODULE = "baselines.export.longrange_cli"
PROTOCOL_MODULE = "baselines.experiments.protocols.cli"
ORDER = ("E2g", "E2c", "E2d", "E2a", "E2b", "E2e", "E2f", "E2k")
DEFERRED = ("E3", "E5")
TRAIN_PHASES = {f"phase5_{i.lower()}": i for i in (*ORDER, *DEFERRED)}
GROUP_PHASES = {"phase5_e2f_curve": ("E2f", "learning_curve"), "phase5_e2k_sweep": ("E2k", "cutoff_sweep")}
PER_RUN_PROTOCOLS = ("binding_curve", "sn2_generalization", "dipeptide")
PHASES = {
    EXPORT_PHASE: "export every E2 data set under the registry's export names (CPU)",
    **{p: f"train + evaluate {i} (registry tasks, 5 seeds){' [deferred: needs --allow-deferred]' if i in DEFERRED else ''}" for p, i in TRAIN_PHASES.items()},
    **{p: f"{proto} protocol of {i}: one CPU task per group, queued once every member run has metrics.json" for p, (i, proto) in GROUP_PHASES.items()},
}
E2_PRIORITY = 16  # plus the seed: after exports and tuning, before classical (50), the E4 heads (60) and every E1 family (100 and up)
GROUP_PRIORITY = 40
DEFERRED_PRIORITY = 1000


def is_e2_phase(phase: str) -> bool:
    return phase in PHASES


@lru_cache(maxsize=None)
def _registry_tasks(exp_id: str) -> tuple:
    from baselines.experiments import registry

    return tuple(registry.expand(exp_id))


def dataset_keys() -> tuple[str, ...]:
    from baselines.experiments import registry

    keys = {d.key for i in (*ORDER, *DEFERRED) for d in registry.EXPERIMENTS[i].datasets}
    return tuple(sorted(keys - {d.key for d in registry.E1_SETS}))


def _key_of(exp_id: str) -> dict[str, str]:
    from baselines.experiments import registry

    return {d.name: d.key for d in registry.EXPERIMENTS[exp_id].datasets}


def _partition(task, gpu_partition: str | None, pilot: bool) -> str:
    from baselines.slurm.campaign import PARTITION

    kind = "smoke" if pilot else "train_large" if task.resource == "gpu_large" or task.model == "equiformerv2" else "train"
    return gpu_partition or PARTITION[kind]


def _flags(task) -> str:
    sweep = [f"--train-fraction {v}" for k, v in task.sweep if k == "train_fraction"]
    return " ".join(part for part in (task.extra_args, *sweep) if part)


def _kept(task, key: str, models, datasets, seeds, exclude, only) -> bool:
    from baselines.slurm import only_filter

    if (models is not None and task.model not in models) or (datasets is not None and key not in datasets) or task.seed not in seeds:
        return False
    if any(e in (key, task.dataset) or e in (f"{task.model}@{key}", f"{task.model}@{task.dataset}") for e in exclude):
        return False
    return only_filter.keep(only, task.model, (key, task.dataset), {task.experiment})


def _train_jobs(phase: str, exp_id: str, seeds, models, datasets, pilot, gpu_partition, exclude, only) -> list:
    from baselines.slurm.campaign import NO_CAPS, Job

    keys = _key_of(exp_id)
    jobs = []
    for t in _registry_tasks(exp_id):
        if not _kept(t, keys[t.dataset], models, datasets, seeds, exclude, only):
            continue
        per_run = t.protocol if t.protocol in PER_RUN_PROTOCOLS else ""
        jobs.append(Job(phase, "train", all_specs()[t.model].image, t.model, keys[t.dataset], t.split, _partition(t, gpu_partition, pilot), t.seed, None,
                        "", NO_CAPS, experiment=exp_id, run_id=t.task_id, export_id=t.dataset, extra=_flags(t), protocol=per_run))
    return jobs


def _export_jobs(seeds, models, datasets, exclude, only, cpu_partition: str) -> list:
    from baselines.slurm.campaign import NO_CAPS, Job
    from baselines.experiments import registry

    by_name: dict[str, tuple[str, set]] = {}
    for exp_id in ORDER:
        keys = _key_of(exp_id)
        for t in _registry_tasks(exp_id):
            if _kept(t, keys[t.dataset], models, datasets, seeds, exclude, only):
                by_name.setdefault(t.dataset, (keys[t.dataset], set()))[1].add(exp_id)
    split_of = {d.name: d.split for i in ORDER for d in registry.EXPERIMENTS[i].datasets}
    return [Job(EXPORT_PHASE, "export", EXPORT_IMAGE, "-", key, split_of[name], cpu_partition, 0, None, "", NO_CAPS,
                experiment=",".join(sorted(exps)), run_id=f"export_{name}", export_id=name) for name, (key, exps) in sorted(by_name.items())]


def _group_jobs(phase: str, seeds, models, datasets, exclude, only, cpu_partition: str) -> list:
    from baselines.slurm.campaign import NO_CAPS, Job

    exp_id, protocol = GROUP_PHASES[phase]
    keys = _key_of(exp_id)
    members: dict[tuple[str, str], list] = {}
    for t in _registry_tasks(exp_id):
        if _kept(t, keys[t.dataset], models, datasets, seeds, exclude, only):
            members.setdefault((t.model if protocol == "learning_curve" else "-", t.dataset), []).append(t)
    jobs = []
    for (model, name), tasks in sorted(members.items()):
        runs = [{"run_name": t.task_id, "model": t.model, "seed": t.seed} for t in tasks]
        jobs.append(Job(phase, "protocol_group", EXPORT_IMAGE, model, keys[name], tasks[0].split, cpu_partition, 0, None, "", NO_CAPS, experiment=exp_id,
                        run_id=f"{exp_id}__group_{model}_{name}" if model != "-" else f"{exp_id}__group_{name}", export_id=name, protocol=protocol,
                        group_json=json.dumps(runs, sort_keys=True)))
    return jobs


def expand(phase: str, seeds: tuple[int, ...], models, datasets, pilot: bool, cpu_partition: str, gpu_partition: str | None,
           exclude: tuple[str, ...], only: tuple[str, ...], allow_deferred: bool) -> list:
    seeds = seeds[:1] if pilot else seeds
    if phase == EXPORT_PHASE:
        return _export_jobs(seeds, models, datasets, exclude, only, cpu_partition)
    if phase in GROUP_PHASES:
        return _group_jobs(phase, seeds, models, datasets, exclude, only, cpu_partition)
    exp_id = TRAIN_PHASES[phase]
    if exp_id in DEFERRED and not allow_deferred:
        raise ValueError(f"{exp_id} is deferred (spec only); pass --allow-deferred to render it anyway")
    return _train_jobs(phase, exp_id, seeds, models, datasets, pilot, gpu_partition, exclude, only)


def resources_for(job, default: dict) -> dict:
    return standalone.resources_for(job.model, addons.resources_for(job.model, default)) if job.job_type == "train" else default


def priority(job) -> int:
    if job.job_type == "export":
        return 0
    if job.job_type == "protocol_group":
        return GROUP_PRIORITY
    return (DEFERRED_PRIORITY if job.experiment in DEFERRED else E2_PRIORITY) + job.seed


def protocol_file(job, run_dir: str) -> str | None:
    return f"{run_dir}/protocol_{job.protocol}.json" if job.protocol else None


def member_dirs(job, scratch_root: str) -> list[str]:
    phase = next(p for p, i in TRAIN_PHASES.items() if i == job.experiment)
    return [f"{scratch_root}/runs/{phase}/{r['run_name']}" for r in json.loads(job.group_json)]


def _protocol_commands(job, export_dir: str, run_dir: str) -> list[str]:
    out = q(protocol_file(job, run_dir))
    cmd = ["sing", "python", "-m", PROTOCOL_MODULE, job.protocol, "--run-dir", q(run_dir), "--data-dir", q(export_dir), "--model", q(job.model),
           "--seed", str(job.seed), "--dataset-id", q(job.export_id), "--out", out]
    return [f"[[ -f {out} ]] || " + " ".join(cmd)]


def _group_commands(job, scratch_root: str, run_dir: str) -> list[str]:
    dirs = member_dirs(job, scratch_root)
    members = " ".join(q(f"{d}/metrics.json") for d in dirs)
    out = q(protocol_file(job, run_dir))
    cmd = ["sing", "python", "-m", PROTOCOL_MODULE, job.protocol, "--run-dir", *map(q, dirs), "--dataset-id", q(job.export_id), "--out", out]
    return [f"for f in {members}; do [[ -f \"$f\" ]] || {{ echo \"ERROR: member run unfinished: $f\" >&2; exit 2; }}; done", f"mkdir -p {q(run_dir)}",
            f"[[ -f {out} ]] || " + " ".join(cmd)]


def job_commands(job, scratch_root: str, export_dir: str, run_dir: str, epochs: int, extra_adapter_args: str) -> list[str]:
    if job.job_type == "export":
        parts = ["sing", "python", "-m", EXPORT_MODULE, q(job.export_id), "--data-root", q(f"{scratch_root}/data"), "--out", q(export_dir)]
        return [f"if [[ -f {q(export_dir + '/split.json')} ]]; then echo 'export already complete: {export_dir}'; else", "    " + " ".join(parts), "fi"]
    if job.job_type == "protocol_group":
        return _group_commands(job, scratch_root, run_dir)
    extra = " ".join(part for part in (job.extra, extra_adapter_args) if part)
    return train_commands(job.model, export_dir, run_dir, job.seed, epochs, extra) + (_protocol_commands(job, export_dir, run_dir) if job.protocol else [])


def queue_task(job, script: str, log: str, scratch_root: str, export_dir: str, run_dir: str, epochs: int, marker: str | None, max_attempts: int = 3):
    from baselines.slurm.taskqueue import Task

    if job.job_type == "train":
        task = next(t for t in _registry_tasks(job.experiment) if t.task_id == job.run_id)
        queued = task.to_queue_task(script, log, requires=f"{export_dir}/split.json", marker=marker, max_attempts=max_attempts)
        queued.phase, queued.priority = job.phase, priority(job)
        queued.meta.update({"epochs": epochs, "export": job.export_id})
        return queued
    meta = {"model": job.model, "dataset": job.dataset, "seed": job.seed, "experiment": job.experiment, "protocol": job.protocol}
    return Task(id=f"{job.phase}__{job.run_name}", run_name=job.run_name, phase=job.phase, resource="cpu", script=script, log=log, marker=marker,
                priority=priority(job), max_attempts=max_attempts, meta=meta,
                requires_all=[f"{d}/metrics.json" for d in member_dirs(job, scratch_root)] if job.job_type == "protocol_group" else [])


def protocol_problems(job, run_dir: str) -> list[str]:
    from baselines.experiments.protocols import schema

    path = protocol_file(job, run_dir)
    if path is None:
        return []
    if not os.path.isfile(path):
        return [f"missing {os.path.basename(path)}"]
    try:
        result = schema.read_result(path)
    except (OSError, ValueError) as e:
        return [f"{os.path.basename(path)} invalid: {e}"]
    return [] if result.protocol == job.protocol else [f"{os.path.basename(path)} holds protocol {result.protocol!r}"]
