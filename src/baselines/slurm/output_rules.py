"""Completeness rules of the add-on, standalone and E4 run directories: final model files and the provenance block of metrics.json."""
from __future__ import annotations

import json
import os

from baselines.slurm import standalone, addons

PROVENANCE_KEYS = ("git_sha", "image_digest", "data_checksum", "config")
TRAIN_DONE = "TRAIN_DONE"
SPK_BEST_MODEL = os.path.join("spk", "best_model")  # SchNetPack run subdirectory of the wrappers
SOLVATION_CKPT = "solvation_ckpt.pt"


def final_files(model: str) -> list[str]:
    """Paths (relative to the run directory) that must exist once the model has finished training."""
    if model.startswith("mace_"):
        return [f"{model}.model"]
    if model.startswith("painn_"):
        return [TRAIN_DONE, SPK_BEST_MODEL]
    if addons.is_solvation(model):
        return [SOLVATION_CKPT]
    if standalone.is_standalone(model):
        return list(standalone.FINAL_FILES[model])
    return []


def provenance_problems(metrics_path: str) -> list[str]:
    try:
        with open(metrics_path) as f:
            block = json.load(f).get("provenance")
    except (OSError, ValueError):
        return []  # check_metrics reports an unreadable file
    if not isinstance(block, dict):
        return ["metrics.json has no provenance block"]
    return [f"provenance lacks {key}" for key in PROVENANCE_KEYS if key not in block]


def extra_problems(model: str, run_dir: str) -> list[str]:
    if not (addons.is_addon(model) or addons.is_solvation(model) or standalone.is_standalone(model)):
        return []
    problems = [f"missing {name}" for name in final_files(model) if not os.path.exists(os.path.join(run_dir, name))]
    metrics = os.path.join(run_dir, "metrics.json")
    return problems + (provenance_problems(metrics) if os.path.isfile(metrics) else [])
