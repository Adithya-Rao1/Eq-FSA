"""`--only` of the campaign: keep jobs by model, dataset id and experiment id; tokens of one kind are alternatives, kinds combine with AND."""
from __future__ import annotations

import re
from collections.abc import Iterable

from baselines.slurm.launch import CLASSICAL_FORCEFIELDS, all_specs

EXPERIMENT_ID = re.compile(r"^E\d[a-z]?$")


def classify(only: Iterable[str]) -> tuple[set, set, set]:
    """(experiment ids, models, dataset ids); anything that is neither an id like E2c nor a model name is a dataset id."""
    experiments, models, datasets = set(), set(), set()
    known = {*all_specs(), *CLASSICAL_FORCEFIELDS}
    for token in only:
        (experiments if EXPERIMENT_ID.match(token) else models if token in known else datasets).add(token)
    return experiments, models, datasets


def keep(only: Iterable[str], model: str, dataset_names: Iterable[str], experiments: set) -> bool:
    exp_set, model_set, dataset_set = classify(only)
    if exp_set and not exp_set & set(experiments):
        return False
    if model_set and model != "-" and model not in model_set:
        return False
    return not dataset_set or bool(dataset_set & set(dataset_names))


def job_experiments(job) -> set:
    if job.experiment:
        return set(job.experiment.split(","))
    return {"E4"} if job.model.startswith("solvation_") else {"E1"}


def apply_only(jobs: list, only: Iterable[str]) -> list:
    only = tuple(only or ())
    if not only:
        return jobs
    return [j for j in jobs if j.job_type == "smoke_test" or keep(only, j.model, (j.dataset, j.family, j.export_name), job_experiments(j))]
