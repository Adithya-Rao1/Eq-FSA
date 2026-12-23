"""Synthetic batches and frames shared by the 4G-HDNNP tests."""
from __future__ import annotations

import numpy as np
import torch

from baselines.contract.batch import collate
from baselines.longrange.standalone.hdnnp4g import build_hdnnp4g
from baselines.longrange.standalone.hdnnp4g_data import Frame

DT = torch.float64
SPECIES = (1, 6, 8)
CELL = np.array([[5.0, 0.4, 0.0], [0.0, 5.5, 0.3], [0.0, 0.0, 6.0]])


def small_model(seed: int = 0, **cfg):
    torch.manual_seed(seed)
    return build_hdnnp4g({"species": SPECIES, "hidden": (6, 6), "ewald_eps": 1e-8, **cfg})


def structures(seed: int = 0):
    g = np.random.default_rng(seed)
    return [
        {"positions": g.uniform(0, 5, (5, 3)), "atomic_numbers": [6, 8, 1, 1, 6], "cell": CELL.T, "pbc": [True] * 3, "charge": 0.0},
        {"positions": g.uniform(0, 4, (4, 3)), "atomic_numbers": [8, 1, 1, 6], "charge": 1.0},
        {"positions": g.uniform(0, 4, (5, 3)), "atomic_numbers": [6, 6, 1, 8, 1], "charge": -1.0},
    ]


def batch(seed: int = 0):
    return collate(structures(seed), DT)


def teacher_frames(n: int = 8, seed: int = 0, teacher_seed: int = 7):
    """Frames labelled by a random teacher 4G-HDNNP: energies, forces and charges are exactly representable."""
    teacher = small_model(teacher_seed)
    g = np.random.default_rng(seed)
    frames = []
    for i in range(n):
        z = np.array([6, 8, 1, 1, 6][: 4 + i % 2])
        frames.append(Frame(g.uniform(0, 3.5, (len(z), 3)), z, np.zeros((3, 3)), np.zeros(3, bool), float(i % 3 - 1), 0.0, None, None))
    from baselines.longrange.standalone.hdnnp4g_data import make_batch

    b, _ = make_batch(frames, DT)
    pos = b.positions.clone().requires_grad_(True)
    parts = teacher.parts(b.replace(positions=pos))
    energy = parts["e_elec"] + parts["e_short"]
    (grad,) = torch.autograd.grad(energy.sum(), pos)
    for g_idx, f in enumerate(frames):
        sel = (b.graph_index == g_idx).numpy()
        f.energy, f.forces, f.charges = float(energy[g_idx]), -grad.detach().numpy()[sel], parts["q"].detach().numpy()[sel]
    return frames


def write_export(root, n=(6, 2, 2), seed=0):
    """Tiny export directory (train/val/test extxyz with per-atom REF_charges, split.json) labelled by a teacher model."""
    import json

    from ase import Atoms
    from ase.io import write

    root.mkdir(parents=True, exist_ok=True)
    rec = {"dataset": "synthetic:hdnnp4g", "split": "tiny", "atomic_numbers": [1, 6, 8], "species": ["H", "C", "O"], "splits": {}}
    for k, (name, count) in enumerate(zip(("train", "val", "test"), n)):
        atoms = []
        for f in teacher_frames(count, seed=seed + k, teacher_seed=7):
            a = Atoms(numbers=f.atomic_numbers, positions=f.positions)
            a.info.update({"REF_energy": f.energy, "total_charge": f.charge})
            a.arrays.update({"REF_forces": f.forces, "REF_charges": f.charges})
            atoms.append(a)
        write(str(root / f"{name}.xyz"), atoms, format="extxyz")
        rec["splits"][name] = {"file": f"{name}.xyz", "n": count}
    (root / "split.json").write_text(json.dumps(rec))
    return str(root)
