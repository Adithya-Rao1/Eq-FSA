"""Renders (never submits) the sbatch scripts, task-queue entries and manifest of one campaign phase; the CLI of the campaign."""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict

from baselines.slurm.hparams import DEFAULT_DIR as DEFAULT_HPARAMS_DIR, resolve as resolve_hparams
from baselines.slurm import e2_phases, sweeps, tuning, standalone, addons
from baselines.slurm.jobs import (  # noqa: F401  (re-exported: other modules and tests import these names from campaign)
    ALL_PHASES, ANI1X_CAPS, ANI1X_FILENAME, ANI1X_SPLIT, CAPS, DATASET_FAMILIES, DEFAULT_SEEDS, MD22_MOLECULES, MD22_SPLIT, NO_CAPS, PARTITION, PHASES,
    QM9_SPLIT, RMD17_SPLIT, SPICE_FILENAME, SPICE_SPLIT, SUBSET_SEED, TRAIN_MATRIX, TRAIN_PHASE_DATASETS, Caps, Job, _dataset_specs, _note, cap_suffix,
    expand_phase, parse_caps,
)
from baselines.slurm.launch import (
    SMOKE_IMAGES, classical_commands, export_commands, render_sbatch, render_worker_sbatch, smoke_commands, train_commands, write_script,
)

GPU_RESOURCES = {"cpus_per_task": 8, "mem": "90G", "gpus": 1}
SMOKE_RESOURCES = {"cpus_per_task": 4, "mem": "40G", "gpus": 1}
CPU_RESOURCES = {"cpus_per_task": 8, "mem": "64G", "gpus": 0}



def job_layout(job: Job, scratch_root: str) -> tuple[str, str, str]:
    return (f"{scratch_root}/exports/{job.export_name}", f"{scratch_root}/runs/{job.phase}/{job.run_name}", f"{scratch_root}/{job.image}.sif")


def job_commands(job: Job, scratch_root: str, epochs: int, extra_adapter_args: str) -> list[str]:
    export_dir, run_dir, _ = job_layout(job, scratch_root)
    if job.experiment:
        return e2_phases.job_commands(job, scratch_root, export_dir, run_dir, epochs, extra_adapter_args)
    if job.job_type == "smoke_test":
        return smoke_commands(job.image)
    if job.job_type == "export":
        return export_commands(job.dataset, job.split, f"{scratch_root}/data/{job.data_subpath}", export_dir, *job.caps, SUBSET_SEED)
    if job.job_type == "classical":
        return classical_commands(job.model, export_dir, run_dir, f"{scratch_root}/classical_charges")
    if addons.is_solvation(job.model):
        return addons.solvation_commands(job.model, run_dir, job.dataset, job.split, job.seed, extra_adapter_args)
    return train_commands(job.model, export_dir, run_dir, job.seed, epochs, extra_adapter_args)


def job_hparams(job: Job, hparams_dirs: list[str] | None, cli_epochs: int | None, cli_extra: str) -> tuple[int, str]:
    """(epochs, extra CLI): --epochs, then hparams files, then 1 (pilot); a tuning grid point uses its own budget and flags instead."""
    if job.tag:
        return job.tune_epochs, " ".join(x for x in (job.tune_args, cli_extra) if x)
    if job.job_type != "train":
        return cli_epochs if cli_epochs is not None else 1, cli_extra
    return resolve_hparams(job.model, job.family, hparams_dirs or [DEFAULT_HPARAMS_DIR], cli_epochs, cli_extra)


def render_job(job: Job, scratch_root: str, repo_dir: str, epochs: int, extra_adapter_args: str, time: str | None) -> str:
    _, run_dir, image = job_layout(job, scratch_root)
    commands = job_commands(job, scratch_root, epochs, extra_adapter_args)
    common = dict(partition=job.partition, image=image, run_dir=run_dir, scratch_root=scratch_root, repo_dir=repo_dir, time=time or standalone.walltime(job.model))
    if job.job_type == "smoke_test":
        return render_sbatch(job_name=f"eqfsa_{job.run_name}", commands=commands, smoke=True, **SMOKE_RESOURCES, **common)
    if job.job_type in ("export", "protocol_group"):
        return render_sbatch(job_name=f"eqfsa_{job.run_name}", commands=commands, **CPU_RESOURCES, **common)
    if job.job_type == "classical":
        return render_sbatch(job_name=f"eqfsa_classical_{job.run_name}", commands=commands, **CPU_RESOURCES, **common)
    return render_sbatch(job_name=f"eqfsa_{job.model}_{job.phase}", commands=commands,
                       **e2_phases.resources_for(job, standalone.resources_for(job.model, addons.resources_for(job.model, GPU_RESOURCES))), **common)


FAMILY_PRIORITY = {"rmd17": 1, "qm9": 2, "md22": 3, "ani1x": 4, "spice": 5}  # cheapest first: the order the benchmark is run in


def task_priority(job: Job) -> int:
    """Lower runs first: exports, tuning, classical, E4 heads, then training cheap-to-expensive by family, seed 0 of every model before seed 1."""
    if job.experiment:
        return e2_phases.priority(job)
    if job.job_type == "export":
        return 0
    if job.tag:
        return 10 + FAMILY_PRIORITY.get(job.family, 5)  # E2 and E4 groups: before E2 training (16)
    if job.job_type == "classical":
        return 50
    if addons.is_solvation(job.model):
        return addons.E4_PRIORITY + job.seed  # E2, then E4 heads, then the E1 reruns
    return 100 * FAMILY_PRIORITY.get(job.family, 9) + job.seed


def export_queue(
    jobs: list[Job], queue_dir: str, scratch_root: str, repo_dir: str, hparams_dirs: list[str] | None, cli_epochs: int | None, cli_extra: str,
    cpus_per_task: int = 8, max_attempts: int = 3,
) -> dict[str, int]:
    """Write each job as a task (a bash script, its done-marker, and the export it needs) instead of an sbatch script; re-running adds only missing tasks."""
    from baselines.slurm.run_local import GPU_JOB_TYPES, done_marker, local_script  # lazy: run_local imports this module
    from baselines.slurm.taskqueue import Task, TaskQueue

    queue = TaskQueue(queue_dir)
    added = {"pending": 0, "running": 0, "done": 0, "failed": 0}
    for job in jobs:
        if job.job_type == "smoke_test":
            continue  # smoke tests run as ordinary sbatch jobs
        export_dir, run_dir, _ = job_layout(job, scratch_root)
        epochs, extra = job_hparams(job, hparams_dirs, cli_epochs, cli_extra)
        script_path = os.path.join(queue_dir, "scripts", job.phase, f"{job.run_name}.sh")
        os.makedirs(os.path.dirname(script_path), exist_ok=True)
        with open(script_path, "w") as f:
            f.write(local_script(job, scratch_root, repo_dir, epochs, extra, "apptainer", cpus_per_task, resolve_container=True))
        marker = done_marker(job, scratch_root)
        if job.experiment:
            task = e2_phases.queue_task(job, script_path, os.path.join(queue_dir, "logs", f"{job.run_name}.log"), scratch_root, export_dir, run_dir, epochs,
                                        marker, max_attempts)
            added[queue.add(task)] += 1
            continue
        task = Task(
            id=f"{job.phase}__{job.run_name}", run_name=job.run_name, phase=job.phase, resource="gpu" if job.job_type in GPU_JOB_TYPES else "cpu",
            script=script_path, log=os.path.join(queue_dir, "logs", f"{job.run_name}.log"),
            requires=None if job.job_type == "export" or addons.is_solvation(job.model) else f"{export_dir}/split.json", marker=marker, priority=task_priority(job),
            max_attempts=max_attempts, meta={"model": job.model, "dataset": job.dataset, "seed": job.seed, "epochs": epochs},
        )
        added[queue.add(task)] += 1
    return added


def worker_scripts(
    out_dir: str, queue_dir: str, repo_dir: str, resource: str, partition: str, count: int, gpus: int, cpus_per_gpu: int, mem_per_gpu: str,
    time: str | None, requeue: bool, python: str,
) -> list[str]:
    unit = lambda spec: int(spec.rstrip("GgMm") or 0)  # noqa: E731
    mem = f"{unit(mem_per_gpu) * max(1, gpus)}{mem_per_gpu[-1]}" if resource == "gpu" else CPU_RESOURCES["mem"]
    cpus = cpus_per_gpu * gpus if resource == "gpu" else CPU_RESOURCES["cpus_per_task"]
    paths = []
    for i in range(count):
        name = f"eqfsa_worker_{resource}_{partition}_{i}"
        text = render_worker_sbatch(job_name=name, partition=partition, resource=resource, queue_dir=queue_dir, repo_dir=repo_dir, gpus=gpus,
                                    cpus_per_task=cpus, mem=mem, time=time, requeue=requeue, python=python)
        paths.append(write_script(text, os.path.join(out_dir, "workers", f"{name}.sbatch")))
    return paths


def submit_script(script_paths: list[str], chain: int) -> str:
    lines = [
        "#!/bin/bash",
        "# Generated by baselines.slurm.campaign -- review, then run on the Burgundy login node. Nothing here has been submitted.",
        "set -euo pipefail",
        'cd "$(dirname "${BASH_SOURCE[0]}")"  # script paths below are relative to this file, so the folder can be copied to Burgundy',
        "mkdir -p logs  # Slurm does not create the directory named in --output; each job's .out/.err land here",
    ]
    for path in script_paths:
        lines.append(f'PREV=$(sbatch --parsable "{path}")')
        for _ in range(chain - 1):
            lines.append(f'PREV=$(sbatch --parsable --dependency=afterany:$PREV "{path}")')
    lines.append('echo "submitted; check with: squeue -u $USER"')
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Render (never submit) the sbatch scripts for one phase of the baseline comparison.")
    p.add_argument("--phase", required=True, choices=list(ALL_PHASES))
    p.add_argument("--scratch-root", required=True, help="Burgundy scratch dir holding the .sif images, data/, exports/ and runs/, e.g. $HOME/scratch")
    p.add_argument("--out-dir", required=True, help="where to write the sbatch scripts, submit script and manifest")
    p.add_argument("--epochs", type=int, default=None, help="training epochs for every job; default: the epochs in the hparams files, else 1 (pilot)")
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="training seeds (default 0-4)")
    p.add_argument("--models", nargs="+", default=None, help="ML models (or gaff2 / openff for phase3_classical)")
    p.add_argument("--datasets", nargs="+", default=None, choices=[*DATASET_FAMILIES, *addons.E4_SPLITS, *e2_phases.dataset_keys()],
                   help="dataset families; freesolv, solvtum and combined only for phase4_e4_heads; the E2 keys (dimer_CC, sn2, water, ...) only for the phase5_e2* phases")
    p.add_argument("--only", nargs="+", default=[], metavar="MODEL|DATASET|ID",
                   help="keep only these models (mace), dataset ids (rmd17:aspirin, sn2) and experiment ids (E2c); alternatives within a kind, AND across kinds; smoke tests are kept")
    p.add_argument("--allow-deferred", action="store_true", help="render the deferred ids E3 and E5 (phase5_e3, phase5_e5); never part of a default run")
    p.add_argument("--base-images-only", dest="all_images", action="store_false", help="phase0_smoke: skip mlip-lode and mlip-lorem")
    p.add_argument("--chain", type=int, default=1, help="submit this many dependent copies of each job (5-day walltime cap)")
    p.add_argument("--time", default=None, help="override the partition's default walltime")
    p.add_argument("--repo-dir", default=None, help="Burgundy path of this repo checkout (default: <scratch-root>/Eq-FSA)")
    p.add_argument("--cpu-partition", default=PARTITION["cpu"], help="partition for the CPU-only export and classical jobs")
    p.add_argument("--gpu-partition", default=None, help="use this partition for every GPU job (smoke, train); also pass --time unless it is a known partition")
    p.add_argument("--spice-file", default=SPICE_FILENAME)
    p.add_argument("--ani1x-file", default=ANI1X_FILENAME)
    p.add_argument("--extra-adapter-args", default="", help="verbatim extra CLI text appended to the trainer command")
    p.add_argument("--cap", action="append", default=None, metavar="FAMILY=TRAIN,VAL,TEST",
                   help="override the (train, val, test) frame caps of a dataset family, e.g. md22=none,5000,20000 (repeatable; 'none' = whole split)")
    p.add_argument("--exclude", nargs="+", default=[], metavar="DATASET",
                   help="drop jobs for these dataset ids (e.g. md22:buckyball-catcher) or 'MODEL@DATASET' (e.g. gaff2@md22:buckyball-catcher)")
    p.add_argument("--hparams-dir", action="append", default=None,
                   help="directory of <model>[_<family>].json hyperparameter files (repeatable, later overrides earlier; default: the repo's baselines/hparams)")
    p.add_argument("--tune-scope", choices=tuning.SCOPES[1:], default="short", help="phase1b_tune: grid size (short: 3 learning rates, 3 epochs; full: 4 x 2, 10 epochs)")
    p.add_argument("--tune-epochs", type=int, default=None, help="phase1b_tune: epochs per grid point (default from --tune-scope)")
    p.add_argument("--sweep-file", nargs="?", const=sweeps.SWEEP_PATH, default=None,
                   help="phase1b_tune: render the trials of this sweep file (bare flag: config/hparam_sweeps.yaml) instead of the --tune-scope grid")
    q = p.add_argument_group("task-queue mode (a few long worker allocations instead of one sbatch job per run)")
    q.add_argument("--queue-dir", default=None,
                   help="write every job as a task in this queue directory (under $HOME/scratch) and render worker scripts; no per-job sbatch scripts")
    q.add_argument("--workers", type=int, default=4, help="GPU worker allocations to render (the gpu_v100s QoS allows 4 submitted jobs)")
    q.add_argument("--worker-gpus", type=int, default=2, help="GPUs per GPU worker; 4 workers x 2 GPUs = the 8 GPUs a user may hold on gpu_v100s")
    q.add_argument("--worker-cpus-per-gpu", type=int, default=6, help="6 keeps 8 GPUs inside the 48-CPU per-user limit")
    q.add_argument("--worker-mem-per-gpu", default="40G", help="memory per GPU; check the node's RealMemory with scontrol before submitting")
    q.add_argument("--worker-time", default=None, help="walltime of a worker (default: the partition's)")
    q.add_argument("--cpu-workers", type=int, default=2, help="CPU worker allocations for export and classical tasks (partition --cpu-partition)")
    q.add_argument("--no-requeue", action="store_true", help="do not ask Slurm to requeue a worker that stops with tasks left")
    q.add_argument("--worker-python", default="python3", help="python on the compute nodes that runs slurm.worker (standard library only; 3.8+)")
    p.add_argument("--pilot", action="store_true", help="timing pilot: seed 0, one dataset instance per model, gpu_a40-test partition")
    return p


def _write_smoke_scripts(args: argparse.Namespace, jobs: list[Job], scratch: str, repo_dir: str) -> list[str]:
    scripts = []
    for job in (j for j in jobs if j.job_type == "smoke_test"):
        path = os.path.join(args.out_dir, args.phase, f"{job.run_name}.sbatch")
        write_script(render_job(job, scratch, repo_dir, 1, "", args.time), path)
        scripts.append(path)
    if scripts:
        write_script(submit_script([os.path.relpath(p, args.out_dir) for p in scripts], 1), os.path.join(args.out_dir, f"submit_{args.phase}.sh"))
    return scripts


def _queue_mode(args: argparse.Namespace, jobs: list[Job], scratch: str) -> int:
    queue_dir = os.path.abspath(args.queue_dir) if not args.queue_dir.startswith("$") else args.queue_dir
    repo_dir = args.repo_dir or f"{scratch}/Eq-FSA"
    state = export_queue(jobs, queue_dir, scratch, repo_dir, args.hparams_dir, args.epochs, args.extra_adapter_args)
    n_gpu = sum(1 for j in jobs if j.job_type == "train")
    n_cpu = sum(1 for j in jobs if j.job_type in ("export", "classical", "protocol_group"))
    smoke = _write_smoke_scripts(args, jobs, scratch, repo_dir)
    print(f"[campaign] queue {queue_dir}: {state} ({n_gpu} GPU task(s), {n_cpu} CPU task(s) in this phase)")
    submit = ["#!/bin/bash", "# Generated by baselines.slurm.campaign --queue-dir. Submits the worker allocations; the tasks are already in the queue.",
              "set -euo pipefail", 'cd "$(dirname "${BASH_SOURCE[0]}")"', "mkdir -p logs"]
    workers: list[str] = []
    if n_gpu:
        gpu_part = args.gpu_partition or PARTITION["train"]
        workers += worker_scripts(args.out_dir, queue_dir, repo_dir, "gpu", gpu_part, args.workers, args.worker_gpus, args.worker_cpus_per_gpu,
                                  args.worker_mem_per_gpu, args.worker_time, not args.no_requeue, args.worker_python)
    if n_cpu and args.cpu_workers:
        workers += worker_scripts(args.out_dir, queue_dir, repo_dir, "cpu", args.cpu_partition, args.cpu_workers, 0, 0, "0G",
                                  args.worker_time or args.time, not args.no_requeue, args.worker_python)
    submit += [f'sbatch --parsable "{os.path.relpath(w, args.out_dir)}"' for w in workers]
    submit.append('echo "submitted; check with: squeue -u $USER   and   python3 -m baselines.slurm.taskqueue --queue ' + queue_dir + ' status"')
    submit_path = write_script("\n".join(submit) + "\n", os.path.join(args.out_dir, f"submit_workers_{args.phase}.sh"))
    write_script(json.dumps([asdict(j) for j in jobs], indent=1), os.path.join(args.out_dir, f"manifest_{args.phase}.json"))
    if workers or not smoke:
        print(f"[campaign] rendered {len(workers)} worker script(s); review, then run:  bash {submit_path}")
    if smoke:
        print(f"[campaign] rendered {len(smoke)} smoke-test sbatch script(s) (smoke tests are not queue tasks); review, then run:  bash {os.path.join(args.out_dir, f'submit_{args.phase}.sh')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    scratch = args.scratch_root.rstrip("/")
    try:
        jobs = expand_phase(args.phase, tuple(args.seeds), args.spice_file, args.ani1x_file, tuple(args.models) if args.models else None,
                            tuple(args.datasets) if args.datasets else None, args.pilot, args.cpu_partition, args.gpu_partition,
                            parse_caps(args.cap), tuple(args.exclude), args.tune_scope, args.tune_epochs, tuple(args.only), args.allow_deferred, args.all_images,
                            sweeps.load_sweep(args.sweep_file) if args.sweep_file else None)
    except ValueError as err:
        print(f"[campaign] error: {err}", file=sys.stderr)
        return 2
    print(f"[campaign] {args.phase}: {ALL_PHASES[args.phase]}")
    if args.phase == "phase1b_tune" and not args.sweep_file:
        for message in tuning.skip_messages(tuple(args.models) if args.models else None, tuple(args.datasets) if args.datasets else None):
            print(f"[campaign] skipped: {message}")
    if not jobs:
        print("[campaign] no jobs match --models / --datasets for this phase; nothing rendered")
        return 1
    if args.queue_dir:
        return _queue_mode(args, jobs, scratch)
    scripts = []
    for job in jobs:
        path = os.path.join(args.out_dir, args.phase, f"{job.run_name}.sbatch")
        epochs, extra = job_hparams(job, args.hparams_dir, args.epochs, args.extra_adapter_args)
        write_script(render_job(job, scratch, args.repo_dir or f"{scratch}/Eq-FSA", epochs, extra, args.time), path)
        scripts.append(path)
    submit_path = os.path.join(args.out_dir, f"submit_{args.phase}.sh")
    write_script(submit_script([os.path.relpath(p, args.out_dir) for p in scripts], max(1, args.chain)), submit_path)
    write_script(json.dumps([asdict(j) for j in jobs], indent=1), os.path.join(args.out_dir, f"manifest_{args.phase}.json"))
    print(f"[campaign] rendered {len(scripts)} job scripts")
    for note in sorted({j.note for j in jobs if j.note}):
        print(f"[campaign]   note: {note}")
    print(f"[campaign] review, then run on Burgundy:  bash {submit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
