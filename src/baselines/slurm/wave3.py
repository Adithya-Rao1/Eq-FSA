"""Standalone long-range baselines (4G-HDNNP, LODE, LOREM) for the campaign: specs, resource classes and run-directory final files."""
from __future__ import annotations

from baselines.slurm.launch import ModelSpec

# hdnnp4g needs only torch, ase and numpy, which mlip-mpnn (the export image) has; its trainer runs on the GPU when asked (--device cuda).
STANDALONE_SPECS: dict[str, ModelSpec] = {
    "hdnnp4g": ModelSpec("mlip-mpnn", "baselines.trainers.hdnnp4g_wrapper", False),
    "lode": ModelSpec("mlip-lode", "baselines.trainers.lode_wrapper", False),
    "lorem": ModelSpec("mlip-lorem", "baselines.trainers.lorem_wrapper", False),
}
STANDALONE_ARGS: dict[str, str] = {"hdnnp4g": "--device cuda"}
NEW_IMAGES = ("mlip-lode", "mlip-lorem")
FINAL_FILES = {"hdnnp4g": ("model.pt", "TRAIN_DONE"), "lode": ("lode.pt", "TRAIN_DONE"), "lorem": ("model.pt", "TRAIN_DONE")}

# PLACEHOLDER resource classes and walltimes until a timed run (None: the partition default of launch.py).
STANDALONE_RESOURCES: dict[str, dict] = {
    "hdnnp4g": {"cpus_per_task": 8, "mem": "32G", "gpus": 1, "time": "2-00:00:00"},
    "lode": {"cpus_per_task": 8, "mem": "90G", "gpus": 1, "time": "2-00:00:00"},
    "lorem": {"cpus_per_task": 8, "mem": "90G", "gpus": 1, "time": "2-00:00:00"},
}


def is_standalone(model: str) -> bool:
    return model in STANDALONE_SPECS


def resources_for(model: str, default: dict) -> dict:
    """GPU class of the campaign unless the model has its own; the walltime is returned under 'time' only when a placeholder is set."""
    return {k: v for k, v in STANDALONE_RESOURCES[model].items() if k != "time"} if is_standalone(model) else default


def walltime(model: str) -> str | None:
    return STANDALONE_RESOURCES[model].get("time") if is_standalone(model) else None
