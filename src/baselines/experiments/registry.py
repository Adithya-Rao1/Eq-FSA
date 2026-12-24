"""Registry of experiment ids (E1-E5) and their expansion into queue tasks: models x datasets x seeds x sweep points."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from itertools import product
from typing import Optional

from baselines.experiments.protocols import schema as protocol_schema
from baselines.slurm import campaign
from baselines.slurm import standalone, addons
from baselines.slurm.launch import all_specs
from baselines.slurm.taskqueue import Task

MANIFEST_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "data", "manifests", "e2_longrange.json")
SEEDS = campaign.DEFAULT_SEEDS
CUTOFFS = (3.0, 4.5, 6.0, 8.0)
LEARNING_CURVE_FRACTIONS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.9)  # LES (cace-lr-fit fig-2)
E3_FRACTIONS = (0.25, 0.5, 0.75, 1.0)  # provisional, E3 is deferred
QUEUE_RESOURCE = {"gpu_small": "gpu", "gpu_medium": "gpu", "gpu_large": "gpu", "cpu": "cpu"}
PROTOCOLS = ("standard", *protocol_schema.PROTOCOLS, "cost_benchmark")
IMAGES = {"mpnn": "mlip-mpnn", "legacy": "mlip-legacy", "transformer": "mlip-transformer"}
PRIORITY = {"E2": 1, "E4": 2, "E1": 3, "deferred": 4}  # lower first; the cut line is after E1


class RegistryError(ValueError):
    pass


@dataclass(frozen=True)
class ModelInfo:
    name: str
    image: str
    module: str
    family: str  # baseline | addon | charge_row | solvation_head
    charge: str  # embed | none | ignored
    charge_note: str
    task: str = "energy_forces"  # energy_forces | scalar
    periodic: bool = True
    cutoff_flag: str = ""
    extra_args: str = ""
    requires: tuple = ()  # labels the dataset export must carry, e.g. "atomic_charges"

    @property
    def in_launch(self) -> bool:
        return self.name in all_specs()


STANDALONE_CHARGE = {"hdnnp4g": ("qeq", "total charge enters the charge-equilibration constraint"), "lode": ("ignored", "no total-charge input"),
                     "lorem": ("ignored", "no total-charge input in metatrain's lorem")}
STANDALONE_CUTOFF = {"hdnnp4g": "--r-cut", "lode": "--r-cut", "lorem": "--cutoff"}
STANDALONE_REQUIRES = {"hdnnp4g": ("atomic_charges",)}  # the 4G-HDNNP needs per-atom reference charges; LODE and LOREM fit energies and forces only


def _models() -> dict[str, ModelInfo]:
    out: dict[str, ModelInfo] = {}
    ignored = {"mace": "MACE 0.3.9 has no charge input (batch charge is zeros)", "nequip": "no charge input", "allegro": "no charge input",
               "equiformerv2": "no charge input in the fairchem trainer"}
    for name, spec in all_specs().items():
        base = addons.backbone(name)
        sp = base in ("schnet", "painn")
        cutoff = "--cutoff" if sp or base == "equiformerv2" else "--r-max"
        if addons.is_solvation(name):
            out[name] = ModelInfo(name, spec.image, addons.head_module(name), "solvation_head", "ignored", "neutral solutes", task="scalar", periodic=False)
        elif standalone.is_standalone(name):
            charge, note = STANDALONE_CHARGE[name]
            out[name] = ModelInfo(name, spec.image, spec.module, "standalone", charge, note, cutoff_flag=STANDALONE_CUTOFF[name],
                                  requires=STANDALONE_REQUIRES.get(name, ()))
        elif addons.is_addon(name):
            ab = name.partition("_")[0]
            note = ignored["mace"] if ab == "mace" else "no --charge flag in the add-on wrapper"
            out[name] = ModelInfo(name, spec.image, spec.module, "addon", "ignored", note, cutoff_flag=cutoff)
        elif name in addons.NOCHARGE_SPECS:
            out[name] = ModelInfo(name, spec.image, spec.module, "charge_row", "none", "explicit no-charge-input row", cutoff_flag=cutoff)
        else:
            out[name] = ModelInfo(name, spec.image, spec.module, "baseline", "embed" if sp else "ignored",
                                  "SpookyNet-style charge embedding" if sp else ignored[name], cutoff_flag=cutoff, extra_args="--charge embed" if sp else "")
    return out


MODELS = _models()
BASELINES = ("mace", "nequip", "allegro", "schnet", "painn", "equiformerv2")
ADDONS = ("mace_les", "painn_les", "mace_rsa", "painn_rsa", "painn_ewald", "mace_ewald")
STANDALONE = tuple(standalone.STANDALONE_SPECS)  # hdnnp4g, lode, lorem
LONGRANGE_STANDALONE = ("lode", "lorem")  # run on every E2 set; E1 and the cutoff sweep keep the 12 models and the six baselines
NOCHARGE = tuple(addons.NOCHARGE_SPECS)
SOLVATION = tuple(addons.SOLVATION_SPECS)


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    split: str
    resource: str = "gpu_medium"
    manifest_id: Optional[str] = None
    manifest_paths: tuple = ()
    periodic: bool = False
    charge_varies: bool = False
    target: str = "energy_forces"
    split_seed: bool = True  # False: fixed split, seeds vary initialization only
    export_name: str = ""
    extra_args: str = ""
    provides: tuple = ()  # labels the export carries beyond energy and forces

    @property
    def name(self) -> str:
        return self.export_name or f"{self.key.replace(':', '-')}_{self.split}"


def _e1_datasets() -> tuple[DatasetSpec, ...]:
    from baselines.datasets.splits import RMD17_MOLECULES

    def spec(key, split, family, resource="gpu_medium", target="energy_forces"):
        name = f"{key.replace(':', '-')}_{split}{campaign.cap_suffix(family, campaign.CAPS.get(family, campaign.NO_CAPS))}"
        return DatasetSpec(key, split, resource, target=target, export_name=name)

    return (*(spec(f"rmd17:{m}", campaign.RMD17_SPLIT, "rmd17", "gpu_small") for m in RMD17_MOLECULES),
            *(spec(f"md22:{m}", campaign.MD22_SPLIT, "md22") for m in campaign.MD22_MOLECULES),
            spec("qm9", campaign.QM9_SPLIT, "qm9", "gpu_large", "energy"), spec("ani1x", campaign.ANI1X_SPLIT, "ani1x", "gpu_large"),
            spec("spice", campaign.SPICE_SPLIT, "spice", "gpu_large"))


E1_SETS = _e1_datasets()
DIMER_CLASSES = {0: "CC", 2: "CA", 3: "PA", 4: "CP", 5: "PP", 6: "AA"}
CHARGE_LABEL = "atomic_charges"
KO_SETS = (("ko_c10", "both.xyz", "C10H2 (charge 0) and C10H3+", True), ("ko_ag3", "Ag-cluster.xyz", "Ag3 charge -1 and +1", True),
           ("ko_nacl", "NaCl.xyz", "Na8Cl8+ and Na9Cl8+, total charge +1 in every frame", False))
_E2A = "longrange/e2a_dimers"
_KO = "longrange/e2e_ko"
E2A_SETS = tuple(DatasetSpec(f"dimer_{cls}", "fixed_train_test", "gpu_small", "E2a", (f"{_E2A}/train-id{i}.xyz", f"{_E2A}/test-id{i}.xyz"), True, split_seed=False)
                 for i, cls in DIMER_CLASSES.items())
E2B = DatasetSpec("sn2", "dissimilar_90_10", "gpu_large", "E2b", ("longrange/e2b/sn2_reactions.npz",), charge_varies=True)
E2C = DatasetSpec("random_charges", "random_80_10_10", "gpu_medium", "E2c", ("longrange/e2c_random_charge/random_charge.xyz",))
E2D = DatasetSpec("nacl_liquid", "mlab_80_10_10", "gpu_medium", "E2d", ("longrange/e2d/ML_AB_NaCl_liquid",), True)
E2E_SETS = (*(DatasetSpec(k, "random_90_10", "gpu_medium", "E2e", (f"{_KO}/{f}",), False, varies, provides=(CHARGE_LABEL,)) for k, f, _, varies in KO_SETS),
            DatasetSpec("ko_aumgo", "random_90_10", "gpu_medium", "E2e", (f"{_KO}/Au-MgO-Al.xyz",), True, provides=(CHARGE_LABEL,)))
E2F_SETS = (DatasetSpec("water", "random_80_10_10", "gpu_medium", "E2f", ("longrange/e2f_water/water.xyz",), True),
            DatasetSpec("water_rpbe", "test_50", "gpu_medium", "E2f-rpbe", ("longrange/e2f_water_rpbe/H2O_RPBE-D3.xyz",), True))
E2G = DatasetSpec("dipeptides", "glu_arg_test", "gpu_small", "E2g", tuple(f"longrange/e2g_dipeptides_crosscheck/spice-dipep-dipolar_{s}.xyz" for s in ("train", "val", "test")),
                  split_seed=False)
E4_SETS = (*(DatasetSpec("freesolv", s, "gpu_small", target="scalar", extra_args=f"--dataset freesolv --split-kind {s}") for s in ("random", "scaffold")),
           *(DatasetSpec(k, s, "gpu_small", target="scalar", extra_args=f"--dataset {k} --split-kind {s}")
             for k in ("solvtum", "combined") for s in ("random", "solute", "solvent")))
E3_SETS = tuple(d for d in E1_SETS if d.key in ("rmd17:aspirin", "md22:Ac-Ala3-NHMe"))


@dataclass(frozen=True)
class ExperimentSpec:
    id: str
    paper_item: str
    datasets: tuple
    models: tuple
    protocol: str = "standard"
    nocharge: tuple = ()
    sweep: dict = field(default_factory=dict)
    seeds: tuple = SEEDS
    priority: int = PRIORITY["E2"]
    deferred: bool = False


def _e2(id, item, datasets, protocol="standard", models=BASELINES + ADDONS + LONGRANGE_STANDALONE, **kw):
    return ExperimentSpec(id, item, tuple(datasets), models, protocol, NOCHARGE, **kw)


EXPERIMENTS: dict[str, ExperimentSpec] = {s.id: s for s in (
    ExperimentSpec("E1", "E1 standard accuracy, all 12 models (rMD17, MD22, QM9, ANI-1x, SPICE)", E1_SETS, BASELINES + ADDONS, priority=PRIORITY["E1"]),
    _e2("E2a", "E2a dimer binding curves, one dimer per class", E2A_SETS, "binding_curve"),
    _e2("E2b", "E2b SN2 reactions, dissimilar 90/10 split", (E2B,), "sn2_generalization"),
    _e2("E2c", "E2c random charges, 128 atoms", (E2C,)),
    _e2("E2d", "E2d liquid NaCl", (E2D,)),
    _e2("E2e", "E2e Ko et al. charge-transfer sets", E2E_SETS, models=BASELINES + ADDONS + STANDALONE),
    _e2("E2f", "E2f bulk water (revPBE0-D3 and RPBE-D3), learning curves", E2F_SETS, "learning_curve", sweep={"train_fraction": LEARNING_CURVE_FRACTIONS}),
    _e2("E2g", "E2g SPICE polar dipeptides, glu-arg test", (E2G,), "dipeptide"),
    ExperimentSpec("E2k", "E2k cutoff sweep on E2c, E2d, E2f", (E2C, E2D, *E2F_SETS), BASELINES, "cutoff_sweep", sweep={"cutoff": CUTOFFS}),
    ExperimentSpec("E3", "E3 generalization learning curves (deferred)", E3_SETS, BASELINES + ADDONS, "learning_curve",
                   sweep={"train_fraction": E3_FRACTIONS}, priority=PRIORITY["deferred"], deferred=True),
    ExperimentSpec("E4", "E4 solvation free energy, FreeSolv and Solv@TUM", E4_SETS, SOLVATION, priority=PRIORITY["E4"]),
    ExperimentSpec("E5", "E5 cost and ablations (deferred, spec only)", (), BASELINES + ADDONS, "cost_benchmark", priority=PRIORITY["deferred"], deferred=True),
)}
NOT_REGISTERED = {"E2h": "dropped (phosphorene exfoliation reference curve is not in the public data)", "E2i": "dropped (OE62)",
                  "E2j": "not registered (optional sets, undecided)"}


@dataclass(frozen=True)
class ExperimentTask:
    experiment: str
    model: str
    dataset: str
    split: str
    seed: int
    protocol: str
    resource: str
    priority: int
    sweep: tuple
    charge_handling: str
    extra_args: str
    deferred: bool
    in_launch: bool
    manifest_id: Optional[str]

    @property
    def task_id(self) -> str:
        tail = "".join(f"_{k}{v}" for k, v in self.sweep)
        return f"{self.experiment}__{self.model}_{self.dataset}{tail}_s{self.seed}"

    def line(self) -> str:
        sweep = " ".join(f"{k}={v}" for k, v in self.sweep) or "-"
        return (f"{self.experiment} | {self.model} | {self.dataset} | {self.split} | seed {self.seed} | {self.resource} | sweep {sweep} | "
                f"charge {self.charge_handling} | protocol {self.protocol}" + ("" if self.in_launch else " | launch=MISSING"))

    def to_queue_task(self, script: str, log: str, requires: Optional[str] = None, marker: Optional[str] = None, max_attempts: int = 3) -> Task:
        meta = {"model": self.model, "dataset": self.dataset, "split": self.split, "seed": self.seed, "experiment": self.experiment,
                "protocol": self.protocol, "sweep": dict(self.sweep), "extra_args": self.extra_args}
        return Task(id=self.task_id, run_name=self.task_id, phase=self.experiment, resource=QUEUE_RESOURCE[self.resource], script=script, log=log,
                    requires=requires, marker=marker, priority=self.priority, max_attempts=max_attempts, meta=meta)


def load_manifest(path: Optional[str] = None) -> dict:
    with open(path or MANIFEST_PATH) as f:
        return json.load(f)


def check_manifest(spec: DatasetSpec, manifest: dict) -> None:
    by_path = {e["path"]: e for e in manifest["entries"]}
    for rel in spec.manifest_paths:
        entry = by_path.get(rel)
        if entry is None or entry["id"] != spec.manifest_id:
            raise RegistryError(f"dataset {spec.key!r} needs manifest entry {rel!r} (id {spec.manifest_id!r}); not found in the data manifest")
    if spec.manifest_id and not spec.manifest_paths:
        raise RegistryError(f"dataset {spec.key!r} names manifest id {spec.manifest_id!r} but lists no paths")


def check_pair(model: ModelInfo, dataset: DatasetSpec, experiment: str) -> str:
    if model.task != dataset.target and not (dataset.target == "energy" and model.task == "energy_forces"):
        raise RegistryError(f"{experiment}: model {model.name!r} predicts {model.task} but dataset {dataset.key!r} needs {dataset.target}")
    if dataset.periodic and not model.periodic:
        raise RegistryError(f"{experiment}: model {model.name!r} does not support the periodic dataset {dataset.key!r}")
    missing = [label for label in model.requires if label not in dataset.provides]
    if missing:
        raise RegistryError(f"{experiment}: model {model.name!r} needs {', '.join(missing)} labels but dataset {dataset.key!r} does not provide them")
    if experiment == "E1" and model.charge == "embed":
        return "none (E1 runs the campaign job: no charge input)"
    if model.charge != "ignored":
        return model.charge
    return f"ignored ({model.charge_note})" if dataset.charge_varies else "ignored (charge fixed within the dataset)"


def get_experiment(exp_id: str) -> ExperimentSpec:
    if exp_id in NOT_REGISTERED:
        raise RegistryError(f"experiment {exp_id!r} is {NOT_REGISTERED[exp_id]}")
    if exp_id not in EXPERIMENTS:
        raise RegistryError(f"unknown experiment id {exp_id!r}; known ids: {', '.join(EXPERIMENTS)}")
    return EXPERIMENTS[exp_id]


def _model(name: str) -> ModelInfo:
    if name not in MODELS:
        raise RegistryError(f"unknown model {name!r}; known models: {', '.join(MODELS)}")
    return MODELS[name]


def expand(exp_id: str, manifest: Optional[dict] = None) -> list[ExperimentTask]:
    spec = get_experiment(exp_id)
    if spec.protocol not in PROTOCOLS:
        raise RegistryError(f"{exp_id}: unknown protocol {spec.protocol!r}; known protocols: {', '.join(PROTOCOLS)}")
    manifest = manifest if manifest is not None else load_manifest()
    sweep_points = [()] if not spec.sweep else [tuple(zip(spec.sweep, v)) for v in product(*spec.sweep.values())]
    tasks = []
    for ds in spec.datasets:
        check_manifest(ds, manifest)
        names = (*spec.models, *(spec.nocharge if ds.charge_varies else ()))
        for model, seed, point in product(names, spec.seeds, sweep_points):
            info = _model(model)
            cutoff = dict(point).get("cutoff")
            args = " ".join(a for a in (info.extra_args if spec.id != "E1" else "", ds.extra_args, f"{info.cutoff_flag} {cutoff}" if cutoff is not None else "") if a)
            tasks.append(ExperimentTask(spec.id, model, ds.name, ds.split, seed, spec.protocol, ds.resource, spec.priority * 1000 + seed, point,
                                        check_pair(info, ds, spec.id), args, spec.deferred, info.in_launch, ds.manifest_id))
    return tasks
