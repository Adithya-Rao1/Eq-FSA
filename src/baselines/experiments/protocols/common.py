"""Shared helpers: ASE frames from arrays and scoring of a frame subset through the shared evaluator."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from baselines.evaluation.evaluate import score
from baselines.export.extxyz import CHARGE_KEY, ENERGY_KEY, FORCES_KEY


def frames_from_arrays(numbers: Sequence[np.ndarray], positions: Sequence[np.ndarray], energies: np.ndarray, forces: Sequence[np.ndarray],
                       charges: np.ndarray | None = None, cell: float | None = None) -> list:
    from ase import Atoms

    frames = []
    for i, (z, r, f) in enumerate(zip(numbers, positions, forces)):
        a = Atoms(numbers=np.asarray(z), positions=np.asarray(r, dtype=np.float64))
        if cell is not None:
            a.set_cell(np.eye(3) * cell)
            a.set_pbc(True)
        a.info[ENERGY_KEY] = float(energies[i])
        a.arrays[FORCES_KEY] = np.asarray(f, dtype=np.float64)
        if charges is not None:
            a.info[CHARGE_KEY] = float(charges[i])
        frames.append(a)
    return frames


def score_subset(frames: Sequence, pred_energy: np.ndarray, pred_forces: Sequence[np.ndarray], idx: Sequence[int]) -> dict:
    idx = [int(i) for i in idx]
    return score([frames[i] for i in idx], np.asarray(pred_energy)[idx], [pred_forces[i] for i in idx])
