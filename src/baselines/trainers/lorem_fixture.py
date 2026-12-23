"""Tiny mixed molecule/periodic export (analytic pair-energy labels) and a small LOREM size for end-to-end checks."""
from __future__ import annotations

import glob
import os
import re

import numpy as np

from baselines.export.longrange_export import write_splits

TINY_MODEL = {"num_features": 16, "num_spherical_features": 4, "max_degree": 3, "num_radial": 8}
SPECIES = np.array([8, 1, 1, 6, 1])
CELL_EDGE = 7.0  # above the 5 A cutoff, so a periodic frame has images beyond its own atoms
PAIR_SCALE, PAIR_RANGE = 0.01, 1.0


def pair_energy_forces(numbers: np.ndarray, positions: np.ndarray) -> tuple[float, np.ndarray]:
    # E = sum_{i<j} s Z_i Z_j exp(-r_ij / range), no images; F = -dE/dx
    d = positions[:, None, :] - positions[None, :, :]
    r = np.linalg.norm(d, axis=-1)
    np.fill_diagonal(r, np.inf)
    w = PAIR_SCALE * numbers[:, None] * numbers[None, :] * np.exp(-r / PAIR_RANGE)
    return float(0.5 * w.sum()), ((w / (PAIR_RANGE * r))[..., None] * d).sum(axis=1)


def make_frames(n: int, rng: np.random.Generator, periodic: bool | None = None) -> list[dict]:
    # periodic=None alternates molecule and periodic frames; periodic frames carry a total charge so the exported tag is exercised
    frames = []
    for i in range(n):
        pos = rng.normal(scale=0.9, size=(len(SPECIES), 3)) + np.arange(len(SPECIES))[:, None] * 0.7
        energy, forces = pair_energy_forces(SPECIES, pos)
        is_periodic = (i % 2 == 1) if periodic is None else periodic
        frame = {"atomic_numbers": SPECIES, "positions": pos, "energy": energy, "forces": forces}
        if is_periodic:
            frame.update(cell=np.eye(3) * CELL_EDGE, pbc=[True] * 3, charge=1.0)
        frames.append(frame)
    return frames


def write_tiny_export(out_dir: str, seed: int = 0, n_train: int = 16, n_val: int = 4, n_test: int = 4, periodic: bool | None = None) -> dict:
    g = np.random.default_rng(seed)
    frames = {"train": make_frames(n_train, g, periodic), "val": make_frames(n_val, g, periodic), "test": make_frames(n_test, g, periodic)}
    return write_splits(frames, out_dir, "lorem_tiny", "lorem_tiny")


def logged_epochs(run_dir: str) -> list[tuple[int, float, float]]:
    # (epoch, learning rate, training loss) per logged line of every launch, oldest launch first
    rows = []
    for log in sorted(glob.glob(os.path.join(run_dir, "outputs", "*", "*", "train.log"))):
        for line in open(log):
            m = re.search(r"Epoch:\s+(\d+) \| learning rate: (\S+) \| training loss: (\S+)", line)
            if m:
                rows.append((int(m[1]), float(m[2]), float(m[3])))
    return rows
