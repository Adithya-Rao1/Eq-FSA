"""E2a charged and polar dimer loader: fixed train/test files per monomer class, total charge from chargeA + chargeB; the energy is the all-electron total."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from baselines.datasets.water import Labeled, check_frame_count, checked_path, structure_from_atoms, to_labeled

SPLITS = ("train", "test")
BINDING_KEYS = ("energyA", "energyB", "inter_energy")  # exported as frame tags; total = energyA + energyB + inter_energy


@dataclass
class DimerConfig:
    classes: dict[int, str] = field(default_factory=lambda: {0: "CC", 2: "CA", 3: "PA", 4: "CP", 5: "PP", 6: "AA"})
    rel_dir: str = "longrange/e2a_dimers"


def dimer_charge(atoms) -> float:
    return float(atoms.info["chargeA"]) + float(atoms.info["chargeB"])


def load_dimers(root: Path | None = None, manifest: dict | None = None, verify: bool = True,
                cfg: DimerConfig | None = None) -> dict[str, Labeled]:
    cfg = cfg or DimerConfig()
    out = {}
    for split in SPLITS:
        structures, meta = [], []
        for dimer_id, cls in cfg.classes.items():
            rel = f"{cfg.rel_dir}/{split}-id{dimer_id}.xyz"
            path, entry = checked_path(rel, root, manifest, verify)
            frames = _read_with_meta(path, cls)
            check_frame_count(len(frames[0]), entry, rel)
            structures += frames[0]
            meta += [{**m, "dimer_id": dimer_id} for m in frames[1]]
        out[split] = to_labeled(structures, meta)
    return out


def _read_with_meta(path: Path, cls: str) -> tuple[list[dict], list[dict]]:
    from ase.io import read

    atoms = read(path, index=":")
    if any(a.info["label"] != cls for a in atoms):
        raise ValueError(f"{path}: label field disagrees with class {cls}")
    meta = [{"label": cls, "distance": float(a.info["distance"]), **{k: float(a.info[k]) for k in BINDING_KEYS}} for a in atoms]
    return [structure_from_atoms(a, dimer_charge(a)) for a in atoms], meta


def class_indices(labeled: Labeled) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for i, m in enumerate(labeled.meta):
        out.setdefault(m["label"], []).append(i)
    return out
