"""Per-element reference energies by minimum-norm least squares, and a fast composition scan of an exported extxyz split."""
from __future__ import annotations

import re

import numpy as np

from baselines.export.extxyz import ENERGY_KEY

_ENERGY = re.compile(rf"(?:^|\s){ENERGY_KEY}=(\S+)")


def min_norm_references(counts: np.ndarray, energies: np.ndarray) -> np.ndarray:
    """Solution of counts @ e0 = energies with the smallest norm (LAPACK gelsd); columns that are all zero get exactly 0."""
    counts = np.asarray(counts, dtype=np.float64)
    present = counts.any(axis=0)
    out = np.zeros(counts.shape[1])
    if present.any():
        out[present] = np.linalg.lstsq(counts[:, present], np.asarray(energies, dtype=np.float64), rcond=None)[0]
    return out


def scan_composition(path: str, zmax: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """(counts (n_frames, zmax), energies (n_frames,)) read from the text of an exported extxyz file without building Atoms."""
    from ase.data import atomic_numbers

    counts, energies = [], []
    with open(path) as f:
        while True:
            head = f.readline()
            if not head.strip():
                break
            comment = f.readline()
            row = np.zeros(zmax)
            for _ in range(int(head)):
                row[atomic_numbers[f.readline().split(None, 1)[0]]] += 1.0
            counts.append(row)
            energies.append(float(_ENERGY.search(comment).group(1)))
    return np.array(counts).reshape(-1, zmax), np.array(energies)


def rank_deficient_references(path: str) -> dict[int, float] | None:
    """{Z: minimum-norm reference} for the elements of an exported split when its composition matrix is rank-deficient, else None."""
    counts, energies = scan_composition(path)
    present = np.flatnonzero(counts.any(axis=0))
    if len(counts) == 0 or np.linalg.matrix_rank(counts[:, present]) == len(present):
        return None
    values = min_norm_references(counts, energies)
    return {int(z): float(values[z]) for z in present}
