from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

from baselines.config.caps import load_caps
from baselines.datasets.splits import RMD17_MOLECULES
from baselines.slurm.hparams import DEFAULT_DIR as DEFAULT_HPARAMS_DIR, resolve as resolve_hparams
from baselines.slurm import e2_phases, only_filter, sweep_jobs, sweeps, tuning, standalone, addons
from baselines.slurm.launch import (
    CLASSICAL_FORCEFIELDS, CLASSICAL_IMAGE, EXPORT_IMAGE, MODEL_SPECS, SMOKE_IMAGES, all_specs, classical_commands, export_commands, render_sbatch,
    render_worker_sbatch, smoke_commands, train_commands, write_script,
)

MD22_MOLECULES: tuple[str, ...] = (
    "Ac-Ala3-NHMe", "DHA", "stachyose", "AT-AT", "AT-AT-CG-CG", "buckyball-catcher", "double-walled_nanotube",
)

DATASET_FAMILIES = ("qm9", "rmd17", "md22", "spice", "ani1x")
TRAIN_MATRIX: dict[str, tuple[str, ...]] = {model: DATASET_FAMILIES for model in MODEL_SPECS}
CLASSICAL_DATASETS = ("rmd17", "md22", "spice")

DEFAULT_SEEDS = (0, 1, 2, 3, 4)

PHASES: dict[str, str] = {
    "phase0_smoke": "smoke-test every image (imports + CUDA passthrough)",
    "phase1_export": "export every dataset instance to extended XYZ + split.json (CPU)",
    "phase1b_tune": "short hyperparameter grid per (model, dataset family) on one representative instance, seed 0 (opt-in; see --tune-scope)",
    "phase2_train_calibration": "train + evaluate every ML model on QM9 / rMD17 / MD22",
    "phase2_train_spice": "train + evaluate every ML model on SPICE (molecule-level 95/5)",
    "phase2_train_ani1x": "train + evaluate every ML model on the fixed seeded ANI-1x subset",
    "phase3_classical": "GAFF2 / OpenFF on the rMD17, MD22 and SPICE test sets (CPU)",
}
ALL_PHASES: dict[str, str] = {**PHASES, **addons.PHASES, **e2_phases.PHASES}  # PHASES stays the E1 base set; E4 heads and the E2 phases are opt-in
TRAIN_PHASE_DATASETS = {
    "phase2_train_calibration": ("qm9", "rmd17", "md22"),
    "phase2_train_spice": ("spice",),
    "phase2_train_ani1x": ("ani1x",),
}

PARTITION = {
    "smoke": "gpu_a40-test",
    "train": "gpu_v100s",
    "train_large": "gpu_a100", 
    "cpu": "stingy", 
}
GPU_RESOURCES = {"cpus_per_task": 8, "mem": "90G", "gpus": 1}
SMOKE_RESOURCES = {"cpus_per_task": 4, "mem": "40G", "gpus": 1}
CPU_RESOURCES = {"cpus_per_task": 8, "mem": "64G", "gpus": 0}

SPICE_FILENAME = "SPICE-2.0.1.hdf5"  
ANI1X_FILENAME = "ani1x-release.h5" 
QM9_SPLIT = "gilmer_110k_10k_rest"
SPICE_SPLIT = "molecule_95_5_val5" 
RMD17_SPLIT = "rmd17_split_0_val50"  
MD22_SPLIT = "md22_fixed"
ANI1X_SPLIT = "ani1x_group"
CAPS: dict[str, tuple[int | None, int | None, int | None]] = load_caps()  # (train, val, test) per family, from config/caps.yaml
ANI1X_CAPS = CAPS["ani1x"]
SUBSET_SEED = 0
Caps = Tuple[Optional[int], Optional[int], Optional[int]]  # typing, not int | None: this runs at import on a login node of unknown Python version
NO_CAPS: Caps = (None, None, None)


def cap_suffix(family: str, caps: Caps) -> str:
    """ANI-1x keeps its original '_n<train>' name so existing exports are found; other families spell out their caps."""
    if caps == NO_CAPS:
        return ""
    if family == "ani1x":
        return f"_n{caps[0]}"
    return "".join(f"_{tag}{value}" for tag, value in zip(("n", "v", "t"), caps) if value is not None)


def parse_caps(specs: list[str] | None) -> dict[str, Caps]:
    """['md22=none,5000,20000', 'spice=200000,5000,20000'] on top of CAPS. 'none' (or an empty field) keeps a split whole."""
    caps = dict(CAPS)
    for spec in specs or []:
        family, sep, values = spec.partition("=")
        fields = [v.strip().lower() for v in values.split(",")]
        if not sep or family not in DATASET_FAMILIES or len(fields) != 3:
            raise ValueError(f"bad --cap {spec!r}; expected FAMILY=TRAIN,VAL,TEST with FAMILY in {DATASET_FAMILIES} (use 'none' for no cap)")
        caps[family] = tuple(None if f in ("", "none") else int(f) for f in fields)  # type: ignore[assignment]
    return caps
RMD17_NOTE = "rMD17 loader keys verified against malonaldehyde npz"


@dataclass(frozen=True)
class Job:
    phase: str
    job_type: str  # smoke_test | export | train | classical
    image: str
    model: str  # ML model, classical force field, or "-" for export / smoke jobs
    dataset: str
    split: str
    partition: str
    seed: int
    data_subpath: str | None
    note: str
    caps: Caps = NO_CAPS
    tag: str = ""  # tuning runs only: the grid point's name (part of the run name)
    tune_args: str = ""  # tuning runs only: the grid point's trainer flags
    tune_epochs: int = 0  # tuning runs only: the short epoch budget
    experiment: str = ""  # E2 phases: registry id (an export lists every id that uses it)
    run_id: str = ""  # E2 phases: the registry task id, which names the run directory
    export_id: str = ""  # E2 phases: export directory name (the registry's DatasetSpec.name)
    extra: str = ""  # E2 phases: trainer flags of the registry task (cutoff, train fraction, charge handling)
    protocol: str = ""  # E2 phases: protocol_<name>.json this job must leave next to metrics.json
    group_json: str = ""  # E2 group jobs: the member runs (run name, model, seed)

    @property
    def family(self) -> str:
        return self.dataset.partition(":")[0]

    @property
    def export_name(self) -> str:
        if self.export_id:
            return self.export_id
        return f"{self.dataset.replace(':', '-')}_{self.split}{cap_suffix(self.family, self.caps)}"

    @property
    def run_name(self) -> str:
        if self.run_id:
            return self.run_id
        if self.job_type == "smoke_test":
            return f"smoke_{self.image}"
        if self.job_type == "export":
            return f"export_{self.export_name}"
        if self.tag:
            return f"{self.model}_{self.export_name}_tune-{self.tag}_s{self.seed}"
        return f"{self.model}_{self.export_name}_s{self.seed}"


def _dataset_specs(family: str, spice_file: str, ani1x_file: str) -> list[tuple[str, str, str]]:
    if family == "qm9":
        return [("qm9", QM9_SPLIT, "qm9")]
    if family == "rmd17":
        return [(f"rmd17:{mol}", RMD17_SPLIT, "rmd17") for mol in RMD17_MOLECULES]
    if family == "md22":
        return [(f"md22:{mol}", MD22_SPLIT, "md22") for mol in MD22_MOLECULES]
    if family == "spice":
        return [("spice", SPICE_SPLIT, f"spice/{spice_file}")]
    if family == "ani1x":
        return [("ani1x", ANI1X_SPLIT, f"ani1x/{ani1x_file}")]
    raise ValueError(f"unknown dataset family {family!r}")


def _note(family: str) -> str:
    return RMD17_NOTE if family == "rmd17" else ""


def expand_phase(
    phase: str, seeds: tuple[int, ...] = DEFAULT_SEEDS, spice_file: str = SPICE_FILENAME, ani1x_file: str = ANI1X_FILENAME,
    models: tuple[str, ...] | None = None, datasets: tuple[str, ...] | None = None, pilot: bool = False, cpu_partition: str = PARTITION["cpu"],
    gpu_partition: str | None = None, caps: dict[str, Caps] | None = None, exclude: tuple[str, ...] = (),
    tune_scope: str = "short", tune_epochs: int | None = None, only: tuple[str, ...] = (), allow_deferred: bool = False, all_images: bool = True,
    sweep: dict | None = None,
) -> list[Job]:
    """only: model, dataset id and experiment id filters (see slurm.only_filter); allow_deferred renders E3/E5; all_images (default) smoke-tests mlip-lode and mlip-lorem too."""
    if phase not in ALL_PHASES:
        raise ValueError(f"unknown phase {phase!r}; expected one of {sorted(ALL_PHASES)}")
    if e2_phases.is_e2_phase(phase):
        return e2_phases.expand(phase, seeds, models, datasets, pilot, cpu_partition, gpu_partition, exclude, only, allow_deferred)
    if phase == "phase0_smoke" and all_images:
        models = tuple(dict.fromkeys((*(models or ()), "lode", "lorem")))
    jobs = _expand_base(phase, seeds, spice_file, ani1x_file, models, datasets, pilot, cpu_partition, gpu_partition, caps, exclude, tune_scope, tune_epochs, sweep)
    return only_filter.apply_only(jobs, only)


def _expand_base(
    phase: str, seeds: tuple[int, ...], spice_file: str, ani1x_file: str, models: tuple[str, ...] | None, datasets: tuple[str, ...] | None, pilot: bool,
    cpu_partition: str, gpu_partition: str | None, caps: dict[str, Caps] | None, exclude: tuple[str, ...], tune_scope: str, tune_epochs: int | None,
    sweep: dict | None = None,
) -> list[Job]:
    if phase == addons.E4_PHASE:
        return _drop_excluded(addons.expand_e4(seeds, models, datasets, pilot, gpu_partition), exclude)
    named_addons = tuple(m for m in (models or ()) if addons.is_addon(m) or standalone.is_standalone(m))  # add-ons and standalone baselines run only when named in --models
    wanted = lambda family: datasets is None or family in datasets  # noqa: E731
    caps_for = lambda family: (caps if caps is not None else CAPS).get(family, NO_CAPS)  # noqa: E731
    jobs: list[Job] = []

    # gpu_partition replaces every GPU partition below (smoke / train / train_large) for clusters whose partitions differ from Burgundy's
    gpu = lambda kind: gpu_partition or PARTITION[kind]  # noqa: E731

    if phase == "phase0_smoke":
        extra = tuple(dict.fromkeys(all_specs()[m].image for m in named_addons if all_specs()[m].image not in SMOKE_IMAGES))  # images of named standalone baselines
        return [Job(phase, "smoke_test", image, "-", "smoke", "smoke", gpu("smoke"), 0, None, "imports the wrappers and checks torch.cuda")
                for image in (*SMOKE_IMAGES, *extra)]

    if phase == "phase1_export":
        for family in DATASET_FAMILIES:
            if wanted(family):
                for dataset, split, subpath in _dataset_specs(family, spice_file, ani1x_file):
                    jobs.append(Job(phase, "export", EXPORT_IMAGE, "-", dataset, split, cpu_partition, 0, subpath, _note(family), caps_for(family)))
        return _drop_excluded(jobs, exclude)

    if phase == "phase1b_tune" and sweep is not None:
        return _drop_excluded(sweep_jobs.expand(sweep, models, datasets, pilot, gpu_partition, spice_file, ani1x_file, caps, tune_epochs), exclude)

    if phase == "phase1b_tune":
        epochs = tune_epochs or tuning.DEFAULT_TUNE_EPOCHS.get(tune_scope, 0)
        for model in (*MODEL_SPECS, *named_addons):
            if models is not None and model not in models:
                continue
            for family in DATASET_FAMILIES:
                if not wanted(family):
                    continue
                dataset = tuning.REPRESENTATIVE[family]
                split, subpath = next((sp, sub) for d, sp, sub in _dataset_specs(family, spice_file, ani1x_file) if d == dataset)
                for tag, targs in tuning.grid(model, family, tune_scope):
                    jobs.append(Job(phase, "train", all_specs()[model].image, model, dataset, split, gpu("smoke") if pilot else gpu("train"), 0, subpath,
                                    _note(family), caps_for(family), tag, " ".join(f"{k} {v}" for k, v in targs.items()), epochs))
        return _drop_excluded(jobs, exclude)

    if phase in TRAIN_PHASE_DATASETS:
        for model, families in {**TRAIN_MATRIX, **{m: DATASET_FAMILIES for m in named_addons}}.items():
            if models is not None and model not in models:
                continue
            partition = gpu("smoke") if pilot else gpu("train_large" if model == "equiformerv2" else "train")
            for family in families:
                if family not in TRAIN_PHASE_DATASETS[phase] or not wanted(family):
                    continue
                for dataset, split, subpath in _dataset_specs(family, spice_file, ani1x_file):
                    for seed in seeds[:1] if pilot else seeds:
                        jobs.append(Job(phase, "train", all_specs()[model].image, model, dataset, split, partition, seed, subpath, _note(family),
                                        caps_for(family)))
                    if pilot:
                        break  # one dataset instance per (model, family) is enough for timing
        return _drop_excluded(jobs, exclude)

    # phase3_classical: deterministic, so one run per (force field, dataset instance), no seeds
    for forcefield in CLASSICAL_FORCEFIELDS:
        if models is not None and forcefield not in models:
            continue
        for family in CLASSICAL_DATASETS:
            if wanted(family):
                for dataset, split, subpath in _dataset_specs(family, spice_file, ani1x_file):
                    jobs.append(Job(phase, "classical", CLASSICAL_IMAGE, forcefield, dataset, split, cpu_partition, 0, subpath, _note(family),
                                    caps_for(family)))
    return _drop_excluded(jobs, exclude)


def _drop_excluded(jobs: list[Job], exclude: tuple[str, ...]) -> list[Job]:
    """'DATASET' drops that dataset's jobs, 'MODEL@DATASET' only that model's; smoke tests are kept (replaces hand-editing a submit script)."""
    if not exclude:
        return jobs
    def hit(job: Job) -> bool:
        return job.job_type != "smoke_test" and any(
            e == job.dataset or e == f"{job.model}@{job.dataset}" for e in exclude)
    return [j for j in jobs if not hit(j)]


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
