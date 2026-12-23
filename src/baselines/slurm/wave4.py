"""Add-on (LES, RSA, Ewald-MP) and E4 solvation-head models for the campaign: specs, resources, the E4 phase and its job commands."""
from __future__ import annotations

from baselines.slurm.launch import MODEL_SPECS, ModelSpec, q

ADDON_EVAL = "baselines.slurm.addon_eval"
SOLVATION_RUN = "baselines.slurm.solvation_run"
BASES = {"mace": "mlip-mpnn", "painn": "mlip-legacy"}
ADDON_KINDS = ("les", "rsa", "ewald")

ADDON_SPECS: dict[str, ModelSpec] = {
    f"{base}_{kind}": ModelSpec(image, f"baselines.trainers.{base}_{kind}", False, ADDON_EVAL)
    for base, image in BASES.items() for kind in ADDON_KINDS
}

NOCHARGE_BASES = ("schnet", "painn")
NOCHARGE_ARGS = "--charge none"
NOCHARGE_SPECS: dict[str, ModelSpec] = {f"{b}_nocharge": MODEL_SPECS[b] for b in NOCHARGE_BASES}

SOLVATION_BACKBONES = {"schnet": "mlip-legacy", "painn": "mlip-legacy", "nequip": "mlip-mpnn", "allegro": "mlip-mpnn", "mace": "mlip-mpnn",
                       "equiformerv2": "mlip-transformer"}
SOLVATION_SPECS: dict[str, ModelSpec] = {f"solvation_{b}": ModelSpec(image, SOLVATION_RUN, False) for b, image in SOLVATION_BACKBONES.items()}
SOLVATION_HEAD_MODULES = {"equiformerv2": "equiformer"}  # trainers/solvation_<module>.py

E4_PHASE = "phase4_e4_heads"
E4_PRIORITY = 60  # queue priority base: after exports, tuning and classical, before every E1 training family (100 and up)
PHASES = {E4_PHASE: "fine-tune every baseline backbone with a pooled readout head on solvation free energy (FreeSolv, Solv@TUM, combined)"}
E4_SPLITS: dict[str, tuple[str, ...]] = {"freesolv": ("random", "scaffold"), "solvtum": ("random", "solute", "solvent"),
                                         "combined": ("random", "solute", "solvent")}

# Placeholder resource classes until a timed run: heads are small (a few thousand molecules), add-ons cost about their base model.
SOLVATION_RESOURCES = {"cpus_per_task": 4, "mem": "32G", "gpus": 1}


def is_addon(model: str) -> bool:
    return model in ADDON_SPECS


def backbone(model: str) -> str:
    """The model name the wrappers and the evaluator know: a no-charge row is its base model run with --charge none."""
    return model.removesuffix("_nocharge") if model in NOCHARGE_SPECS else model


def is_solvation(model: str) -> bool:
    return model in SOLVATION_SPECS


def resources_for(model: str, default: dict) -> dict:
    return dict(SOLVATION_RESOURCES) if is_solvation(model) else default


def head_module(model: str) -> str:
    backbone = model.removeprefix("solvation_")
    return f"baselines.trainers.solvation_{SOLVATION_HEAD_MODULES.get(backbone, backbone)}"


def solvation_commands(model: str, run_dir: str, dataset: str, split_kind: str, seed: int, extra_args: str = "") -> list[str]:
    run = ["sing", "python", "-m", SOLVATION_RUN, "--head-module", head_module(model), "--dataset", q(dataset), "--split-kind", q(split_kind),
           "--run-dir", q(run_dir), "--seed", str(seed)]
    if extra_args:
        run.append(extra_args)
    return [f"mkdir -p {q(run_dir)}", f"[[ -f {q(run_dir + '/metrics.json')} ]] || " + " ".join(run)]


def expand_e4(seeds: tuple[int, ...], models: tuple[str, ...] | None, datasets: tuple[str, ...] | None, pilot: bool, gpu_partition: str | None):
    from baselines.slurm.campaign import PARTITION, Job

    gpu = lambda kind: gpu_partition or PARTITION[kind]  # noqa: E731
    jobs = []
    for name, spec in SOLVATION_SPECS.items():
        backbone = name.removeprefix("solvation_")
        if models is not None and name not in models and backbone not in models:
            continue
        partition = gpu("smoke") if pilot else gpu("train_large" if backbone == "equiformerv2" else "train")
        for dataset, kinds in E4_SPLITS.items():
            if datasets is not None and dataset not in datasets:
                continue
            for kind in kinds[:1] if pilot else kinds:
                for seed in seeds[:1] if pilot else seeds:
                    jobs.append(Job(E4_PHASE, "train", spec.image, name, dataset, kind, partition, seed, None, ""))
    return jobs
