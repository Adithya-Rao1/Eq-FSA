"""Phase expansion: the Job record, dataset instances and caps, and the job lists of every campaign phase."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from baselines.config.caps import load_caps
from baselines.datasets.splits import RMD17_MOLECULES
from baselines.slurm import e2_phases, only_filter, sweep_jobs, tuning, standalone, addons
from baselines.slurm.launch import CLASSICAL_FORCEFIELDS, CLASSICAL_IMAGE, EXPORT_IMAGE, MODEL_SPECS, SMOKE_IMAGES, all_specs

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
