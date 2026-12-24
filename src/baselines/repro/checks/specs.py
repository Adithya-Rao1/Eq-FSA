"""Which run each reference entry of references.yaml applies to (model, dataset, split, metric key) and which pass rule it uses."""
from __future__ import annotations

import re
from dataclasses import dataclass

ENERGY, FORCE = "energy_mae_meV", "force_mae_meV_per_A"
ENERGY_PER_ATOM = "energy_mae_meV_per_atom"
ENERGY_RMSE_PER_ATOM, FORCE_RMSE = "energy_rmse_meV_per_atom", "force_rmse_meV_per_A"
BASE_MODELS = ("schnet", "painn", "nequip", "allegro", "mace", "equiformerv2")
LR_MODELS = ("mace_les", "mace_rsa", "mace_ewald")
SOLVATION_MODELS = tuple(f"solvation_{b}" for b in ("schnet", "painn", "nequip", "allegro", "mace", "equiformer"))
SR_MODELS = ("mace",)
G4_SETS = {"random-charges": r"random_charges|e2c_random_charges", "nacl": r"nacl_liquid|e2d_nacl"}  # registry key or the dataset id the exporter writes into split.json


@dataclass(frozen=True)
class Spec:
    gate: str
    rule: str  # within | band | paired | exact | gaff | regression
    models: tuple = ()
    dataset: str = ".*"  # regex, fullmatch
    key: str = ""
    split: str | None = None  # regex, search; None skips the check
    n_atoms: int | None = None
    charge: str | None = None  # key of energy_mae_meV_by_charge, for sets that mix charge states
    section: str = "test"

    def matches_dataset(self, dataset) -> bool:
        return isinstance(dataset, str) and re.fullmatch(self.dataset, dataset) is not None

    def matches_split(self, split) -> bool:
        return self.split is None or (isinstance(split, str) and re.search(self.split, split) is not None)


def _build() -> dict[str, Spec]:
    s = {
        "G1-schnet-qm9-u0": Spec("G1", "within", ("schnet",), "qm9", ENERGY, "gilmer_110k"),
        "G1-painn-qm9-u0": Spec("G1", "within", ("painn",), "qm9", ENERGY, "gilmer_110k"),
        "G3-les-shipped-checkpoints": Spec("G3", "exact", (), r"dimer_.+|e2a_dimers|ko_nacl|ko_c10|ko_aumgo", ENERGY_PER_ATOM),
        "G6-gaff-recomputed": Spec("G6", "gaff", (), "freesolv"),
        "G6-gnn-moleculenet-random": Spec("G6", "band", BASE_MODELS + SOLVATION_MODELS, "freesolv", "rmse_kcal_per_mol", "^random$"),
    }
    for model in ("mace", "nequip"):
        for quantity, key in (("energy", ENERGY), ("force", FORCE)):
            s[f"G2-{model}-rmd17-aspirin-{quantity}"] = Spec("G2", "within", (model,), "rmd17:aspirin", key, "rmd17_split_0_val50")
    for group, dataset in G4_SETS.items():
        for kind, models in (("lr", LR_MODELS), ("sr", SR_MODELS)):
            s[f"G4-{group}-{kind}-force"] = Spec("G4", "paired", models, dataset, FORCE)
            s[f"G4-{group}-{kind}-energy"] = Spec("G4", "paired", models, dataset, ENERGY_PER_ATOM)
    for tag, charge, n_atoms in (("c10h2", "+0", 12), ("c10h3p", "+1", 13)):
        s[f"G5-{tag}-4g-energy"] = Spec("G5", "within", ("hdnnp4g",), "ko_c10", ENERGY_PER_ATOM, n_atoms=n_atoms, charge=charge)
        s[f"G5-{tag}-4g-force"] = Spec("G5", "within", ("hdnnp4g",), "ko_c10", FORCE, n_atoms=n_atoms, charge=charge)
    for tag in ("c10", "ag3", "nacl", "aumgo"):
        s[f"G5-{tag}-4g-rmse-energy"] = Spec("G5", "within", ("hdnnp4g",), f"ko_{tag}", ENERGY_RMSE_PER_ATOM)
        s[f"G5-{tag}-4g-rmse-force"] = Spec("G5", "within", ("hdnnp4g",), f"ko_{tag}", FORCE_RMSE)
    return s


SPECS = _build()
G7_SPEC = Spec("G7", "regression", BASE_MODELS, r"qm9|rmd17:.+", ENERGY)
G7_KEYS = (ENERGY, ENERGY_PER_ATOM, FORCE)
GATES = ("G1", "G2", "G3", "G4", "G5", "G6", "G7")


def specs_for(gate: str) -> dict[str, Spec]:
    return {rid: sp for rid, sp in SPECS.items() if sp.gate == gate}
