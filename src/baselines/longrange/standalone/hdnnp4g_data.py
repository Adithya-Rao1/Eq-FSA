"""Frames read from exported extxyz (cell, pbc, total charge, optional per-atom reference charges) and collation into contract batches."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from baselines.contract.batch import Batch, collate
from baselines.export.extxyz import CHARGE_KEY, ENERGY_KEY, FORCES_KEY, read_extxyz

CHARGES_KEY = "REF_charges"


@dataclass
class Frame:
    positions: np.ndarray
    atomic_numbers: np.ndarray
    cell: np.ndarray  # rows are lattice vectors (ASE)
    pbc: np.ndarray
    charge: float
    energy: float
    forces: np.ndarray | None
    charges: np.ndarray | None


@dataclass
class Targets:
    energy: Tensor  # (B,)
    n_atoms: Tensor  # (B,)
    forces: Tensor | None  # (N,3)
    charges: Tensor | None  # (N,)


def frame_total_charge(atoms, charge_key: str = CHARGES_KEY) -> float:
    """total_charge when present, else the rounded sum of the reference atomic charges, else 0."""
    if CHARGE_KEY in atoms.info:
        return float(atoms.info[CHARGE_KEY])
    if charge_key in atoms.arrays:
        return float(round(float(np.sum(atoms.arrays[charge_key]))))
    return 0.0


def load_frames(path: str, charge_key: str = CHARGES_KEY) -> list[Frame]:
    frames = []
    for a in read_extxyz(path):
        frames.append(Frame(
            positions=a.get_positions(), atomic_numbers=a.get_atomic_numbers(), cell=np.array(a.cell), pbc=np.array(a.pbc, dtype=bool),
            charge=frame_total_charge(a, charge_key), energy=float(a.info[ENERGY_KEY]),
            forces=np.array(a.arrays[FORCES_KEY]) if FORCES_KEY in a.arrays else None,
            charges=np.array(a.arrays[charge_key], dtype=float) if charge_key in a.arrays else None,
        ))
    return frames


def make_batch(frames: list[Frame], dtype: torch.dtype = torch.float64, device: str | torch.device = "cpu") -> tuple[Batch, Targets]:
    batch = collate([{"positions": f.positions, "atomic_numbers": f.atomic_numbers, "cell": f.cell.T, "pbc": f.pbc, "charge": f.charge} for f in frames], dtype)
    has_f, has_q = all(f.forces is not None for f in frames), all(f.charges is not None for f in frames)
    cat = lambda xs: torch.as_tensor(np.concatenate(xs), dtype=dtype)  # noqa: E731
    tgt = Targets(
        energy=torch.tensor([f.energy for f in frames], dtype=dtype), n_atoms=torch.tensor([len(f.positions) for f in frames], dtype=dtype),
        forces=cat([f.forces for f in frames]) if has_f else None, charges=cat([f.charges for f in frames]) if has_q else None,
    )
    if torch.device(device).type == "cpu":
        return batch, tgt
    move = lambda t: None if t is None else t.to(device)  # noqa: E731
    return batch.replace(**{k: v.to(device) for k, v in batch.__dict__.items()}), Targets(*(move(getattr(tgt, k)) for k in Targets.__dataclass_fields__))


def composition_counts(frames: list[Frame], species: tuple[int, ...]) -> Tensor:
    lookup = np.full(max(species) + 1, -1)
    lookup[list(species)] = np.arange(len(species))
    return torch.as_tensor(np.stack([np.bincount(lookup[f.atomic_numbers], minlength=len(species)) for f in frames]), dtype=torch.float64)
