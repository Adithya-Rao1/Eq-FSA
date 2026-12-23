"""phase1b_tune jobs from the sweep file: one Job per trial of every requested (model, group), on the group's representative instance, seed 0."""
from __future__ import annotations

from baselines.slurm import sweeps
from baselines.slurm.hparams import args_to_cli
from baselines.slurm.launch import all_specs

E1 = ("qm9", "rmd17", "md22", "ani1x", "spice")
E4 = ("freesolv", "solvtum")
BASELINES = ("schnet", "painn", "nequip", "allegro", "mace", "equiformerv2")


def wanted_models(sweep: dict, models: tuple[str, ...] | None, datasets: tuple[str, ...] | None) -> list[str]:
    """Default: the six baselines; add-ons, standalone models and E4 heads run when named in --models, and a head also when its backbone is named together with freesolv or solvtum."""
    e4 = bool(datasets and set(datasets) & {"freesolv", "solvtum", "combined"})
    heads = [m for m in sweep["models"] if m.startswith("solvation_")]
    if models:
        return [m for m in sweep["models"] if m in models or (e4 and m in heads and m.removeprefix("solvation_") in models)]
    return [m for m in BASELINES if m in sweep["models"]] + (heads if e4 else [])


def _group_kept(sweep: dict, group: str, datasets: tuple[str, ...] | None) -> bool:
    g = sweep["groups"][group]
    return datasets is None or bool(set(datasets) & {group, g["representative"].partition(":")[0], *g["instances"]})


def _registry_extra(model: str, key: str) -> tuple[str, str, str] | None:
    """(export name, split, trainer flags such as the charge handling) of the registry's seed-0 task of this model on this E2 data set; None when the experiment does not run the pair."""
    from baselines.experiments import registry
    from baselines.slurm import e2_phases

    for exp_id in e2_phases.ORDER:
        if exp_id == "E2k":
            continue
        keys = {d.name: d.key for d in registry.EXPERIMENTS[exp_id].datasets}
        for t in e2_phases._registry_tasks(exp_id):
            if t.model == model and t.seed == 0 and keys[t.dataset] == key:
                return t.dataset, t.split, t.extra_args
    return None


def expand(sweep: dict, models, datasets, pilot: bool, gpu_partition: str | None, spice_file: str, ani1x_file: str, caps, tune_epochs: int | None) -> list:
    from baselines.slurm import campaign
    from baselines.slurm.campaign import NO_CAPS, PARTITION, Job

    partition = gpu_partition or PARTITION["smoke" if pilot else "train"]
    jobs = []
    for model in wanted_models(sweep, models, datasets):
        image = all_specs()[model].image
        for group in sweep["models"][model]["families"]:
            if not _group_kept(sweep, group, datasets):
                continue
            g = sweep["groups"][group]
            rep = g["representative"]
            epochs = 0 if "steps" in g else (tune_epochs or g["epochs"])
            for tag, flags, _ in sweeps.trials_labeled(sweep, model, group):
                trial = args_to_cli(flags)
                if group in E1:
                    split, subpath = next((sp, sub) for d, sp, sub in campaign._dataset_specs(group, spice_file, ani1x_file) if d == rep)
                    fam_caps = (caps if caps is not None else campaign.CAPS).get(group, NO_CAPS)
                    jobs.append(Job("phase1b_tune", "train", image, model, rep, split, partition, 0, subpath, campaign._note(group), fam_caps, tag, trial, epochs))
                elif group in E4:
                    dataset, _, split = rep.partition(":")
                    jobs.append(Job("phase1b_tune", "train", image, model, dataset, split, partition, 0, None, "", NO_CAPS, tag, f"{trial} --max-steps {g['steps']}", 0))
                else:
                    found = _registry_extra(model, rep)
                    if found is None:
                        continue
                    export, split, extra = found
                    jobs.append(Job("phase1b_tune", "train", image, model, rep, split, partition, 0, None, "", NO_CAPS, tag, f"{extra} {trial}".strip(), epochs,
                                    export_id=export))
    return jobs
