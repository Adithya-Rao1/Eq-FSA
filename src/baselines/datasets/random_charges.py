"""E2c random-charge loader (extxyz, H and He mark the two charge signs) and the exact classical Coulomb plus repulsive-LJ pair energy used to hand-check it."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

COULOMB_EV_ANGSTROM = 14.399645352  # e^2 / (4 pi eps0) in eV Angstrom
ATOMIC_NUMBER = {"H": 1, "He": 2}


@dataclass(frozen=True)
class RandomChargeConfig:
    charge_by_element: dict[str, float] = field(default_factory=lambda: {"H": 1.0, "He": -1.0})
    lj_epsilon: float = 0.01
    lj_sigma: float = 1.0


@dataclass
class RandomChargeFrames:
    positions: np.ndarray
    numbers: np.ndarray
    charges: np.ndarray
    cell: np.ndarray
    energies: np.ndarray
    forces: np.ndarray


def _field(header: str, key: str) -> str:
    start = header.index(key + "=") + len(key) + 1
    if header[start] == '"':
        return header[start + 1 : header.index('"', start + 1)]
    return header[start:].split()[0]


def load_random_charges(path: str, cfg: RandomChargeConfig = RandomChargeConfig()) -> RandomChargeFrames:
    with open(path) as f:
        lines = f.read().splitlines()
    n_atoms = int(lines[0])
    stride = n_atoms + 2
    n_frames = len(lines) // stride
    if len(lines) % stride:
        raise ValueError(f"{path}: {len(lines)} lines is not a multiple of {stride}")
    cells = np.array([[float(v) for v in _field(lines[i * stride + 1], "Lattice").split()] for i in range(n_frames)]).reshape(n_frames, 3, 3)
    energies = np.array([float(_field(lines[i * stride + 1], "energy")) for i in range(n_frames)])
    body = np.array([lines[i * stride + 2 + j].split() for i in range(n_frames) for j in range(n_atoms)]).reshape(n_frames, n_atoms, 7)
    species = body[:, :, 0]
    unknown = set(np.unique(species)) - set(cfg.charge_by_element)
    if unknown:
        raise ValueError(f"{path}: elements {sorted(unknown)} have no charge in the config")
    charges = np.vectorize(cfg.charge_by_element.__getitem__, otypes=[float])(species)
    numbers = np.vectorize(ATOMIC_NUMBER.__getitem__, otypes=[int])(species)
    values = body[:, :, 1:].astype(np.float64)
    return RandomChargeFrames(values[:, :, :3], numbers, charges, cells, energies, values[:, :, 3:])


def pair_energy_forces(positions: np.ndarray, charges: np.ndarray, cfg: RandomChargeConfig = RandomChargeConfig()) -> tuple[float, np.ndarray]:
    """E = sum_{i<j} [k q_i q_j / r + 4 eps (sigma / r)^12] for an open cluster; forces are the exact analytic gradient."""
    diff = positions[:, None, :] - positions[None, :, :]
    r = np.linalg.norm(diff, axis=-1)
    iu = np.triu_indices(len(positions), k=1)
    qq = charges[:, None] * charges[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        e_pair = COULOMB_EV_ANGSTROM * qq / r + 4.0 * cfg.lj_epsilon * (cfg.lj_sigma / r) ** 12
        dedr = -COULOMB_EV_ANGSTROM * qq / r**2 - 48.0 * cfg.lj_epsilon * cfg.lj_sigma**12 / r**13
        coef = np.where(np.eye(len(positions), dtype=bool), 0.0, -dedr / r)
    return float(e_pair[iu].sum()), (coef[:, :, None] * diff).sum(axis=1)


def write_extxyz(path: str, frames: RandomChargeFrames, symbols: dict[int, str] | None = None) -> None:
    names = symbols or {v: k for k, v in ATOMIC_NUMBER.items()}
    out = []
    for i in range(len(frames.energies)):
        lat = " ".join(repr(float(v)) for v in frames.cell[i].reshape(-1))
        out += [str(frames.positions.shape[1]), f'Lattice="{lat}" Properties=species:S:1:pos:R:3:forces:R:3 energy={float(frames.energies[i])!r} pbc="T T T"']
        out += [f"{names[int(z)]} " + " ".join(f"{v:.8f}" for v in (*p, *f)) for z, p, f in zip(frames.numbers[i], frames.positions[i], frames.forces[i])]
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
