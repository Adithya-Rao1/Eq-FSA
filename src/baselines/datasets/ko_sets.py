"""Loaders for the four E2e charge-transfer sets of Ko et al. (cace-lr-fit fit-4hdnnp-*): energies in eV, forces in eV/A, per-atom reference charges, seeded 90/10 split."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from baselines.datasets.water import Labeled, SplitConfig, check_frame_count, checked_path, split_indices, structure_from_atoms, to_labeled

KO_REL = "longrange/e2e_ko"
CHARGE_SUM_TOL = 1e-4  # measured max |sum(q) - round(sum(q))| over the real files is 5.4e-7
C10_H3_CHARGE = 1.0  # C10H3 is the +1 cation, C10H2 is neutral


@dataclass
class KoLabeled(Labeled):
    charges: Tensor | None = None  # (N,) reference atomic charges in e


@dataclass(frozen=True)
class KoSpec:
    name: str
    rel: str
    charge_array: str  # per-atom charge array of the file; ASE exposes `charge` as the calculator result `charges`
    total_from: str  # "header" (tot_charge), "composition" (C10H2 / C10H3) or "sum" (rounded sum of the reference charges)


KO_SPECS = {
    "ko_c10": KoSpec("ko_c10", f"{KO_REL}/both.xyz", "initial_charges", "composition"),
    "ko_ag3": KoSpec("ko_ag3", f"{KO_REL}/Ag-cluster.xyz", "initial_charges", "header"),
    "ko_nacl": KoSpec("ko_nacl", f"{KO_REL}/NaCl.xyz", "charge", "sum"),
    "ko_aumgo": KoSpec("ko_aumgo", f"{KO_REL}/Au-MgO-Al.xyz", "charge", "sum"),
}


def atom_charges(atoms, array: str) -> np.ndarray:
    if array in atoms.arrays:
        return np.asarray(atoms.arrays[array], dtype=np.float64)
    results = atoms.calc.results if atoms.calc is not None else {}
    if array == "charge" and "charges" in results:
        return np.asarray(results["charges"], dtype=np.float64)
    raise ValueError(f"frame has no per-atom charge array {array!r}")


def total_charge(atoms, spec: KoSpec, q: np.ndarray) -> float:
    rounded = float(round(float(q.sum())))
    if abs(float(q.sum()) - rounded) > CHARGE_SUM_TOL:
        raise ValueError(f"{spec.name}: reference charges sum to {q.sum()!r}, not an integer")
    if spec.total_from == "header":
        total = float(atoms.info["tot_charge"])
    elif spec.total_from == "composition":
        total = C10_H3_CHARGE if atoms.get_chemical_formula() == "C10H3" else 0.0
        if atoms.get_chemical_formula() not in ("C10H2", "C10H3"):
            raise ValueError(f"{spec.name}: unexpected composition {atoms.get_chemical_formula()}")
    else:
        total = rounded
    if total != rounded:
        raise ValueError(f"{spec.name}: total charge {total} disagrees with the reference charge sum {q.sum()!r}")
    return total


def read_ko(path: Path, spec: KoSpec) -> list[dict]:
    from ase.io import read

    out = []
    for atoms in read(path, index=":"):
        q = atom_charges(atoms, spec.charge_array)
        s = structure_from_atoms(atoms, total_charge(atoms, spec, q))
        s["charges"] = q
        out.append(s)
    return out


def split_ko(structures: list[dict], test_fraction: float, seed: int) -> dict[str, KoLabeled]:
    idx = split_indices(len(structures), SplitConfig(n_test=int(round(test_fraction * len(structures))), seed=seed))
    out = {}
    for name, rows in idx.items():
        if rows:
            picked = [structures[i] for i in rows]
            base = to_labeled(picked)
            out[name] = KoLabeled(base.batch, base.energy, base.forces, base.meta, torch.as_tensor(np.concatenate([s["charges"] for s in picked])))
    return out


def load_ko(name: str, root: Path | None = None, manifest: dict | None = None, verify: bool = True, test_fraction: float = 0.1,
            seed: int = 0) -> dict[str, KoLabeled]:
    spec = KO_SPECS[name]
    path, entry = checked_path(spec.rel, root, manifest, verify)
    structures = read_ko(path, spec)
    check_frame_count(len(structures), entry, spec.rel)
    return split_ko(structures, test_fraction, seed)


def load_ko_c10(**kw) -> dict[str, KoLabeled]:
    return load_ko("ko_c10", **kw)


def load_ko_ag3(**kw) -> dict[str, KoLabeled]:
    return load_ko("ko_ag3", **kw)


def load_ko_nacl(**kw) -> dict[str, KoLabeled]:
    return load_ko("ko_nacl", **kw)


def load_ko_aumgo(**kw) -> dict[str, KoLabeled]:
    return load_ko("ko_aumgo", **kw)
