"""Conformance checks every registered model must pass: shapes, dtype, forces, symmetries."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from baselines.contract.batch import Batch, Model, ModelOutput, collate

TOLERANCE = {torch.float64: 1e-12, torch.float32: 1e-5}  # toy model measures 3e-16 and 2e-7


@dataclass
class Result:
    name: str
    error: float
    tol: float

    @property
    def ok(self) -> bool:
        return self.error <= self.tol


def make_test_batch(dtype: torch.dtype = torch.float64, seed: int = 0) -> Batch:
    g = torch.Generator().manual_seed(seed)
    cell = torch.tensor([[4.0, 0.5, 0.0], [0.0, 4.5, 0.3], [0.0, 0.0, 5.0]])
    structures = [
        {"positions": torch.rand(6, 3, generator=g) * 4.0, "atomic_numbers": [6, 8, 1, 1, 11, 17],
         "cell": cell, "pbc": [True, True, True], "charge": 0.0},
        {"positions": torch.rand(4, 3, generator=g) * 4.0, "atomic_numbers": [7, 1, 1, 1],
         "cell": cell, "pbc": [True, True, False], "charge": 1.0},
        {"positions": torch.rand(5, 3, generator=g) * 3.0, "atomic_numbers": [6, 6, 1, 8, 1], "charge": -1.0},
    ]
    return collate(structures, dtype)


def _random_rotation(dtype: torch.dtype, seed: int) -> torch.Tensor:
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(seed), dtype=torch.float64))
    q = q * torch.sign(torch.diagonal(r))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q.to(dtype)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max().clamp_min(1.0)) if a.numel() else 0.0


def run_checks(model: Model, dtype: torch.dtype = torch.float64) -> list[Result]:
    tol = TOLERANCE[dtype]
    b = make_test_batch(dtype)
    n, nb = b.positions.shape[0], b.num_graphs
    out = model(b)
    results: list[Result] = []

    def add(name: str, error: float) -> None:
        results.append(Result(name, error, tol))

    shapes_ok = out.energy.shape == (nb,) and out.forces.shape == (n, 3)
    add("shapes", 0.0 if shapes_ok else float("inf"))
    dtype_ok = out.energy.dtype == dtype and out.forces.dtype == dtype
    add("dtype", 0.0 if dtype_ok else float("inf"))
    if not (shapes_ok and dtype_ok and torch.isfinite(out.energy).all() and torch.isfinite(out.forces).all()):
        return results

    probe = b.replace(positions=b.positions.clone().requires_grad_(True))
    probed = model(probe)
    (grad,) = torch.autograd.grad(probed.energy.sum(), probe.positions)
    add("force_is_minus_energy_gradient", _rel(out.forces, -grad))

    r = _random_rotation(dtype, 1)
    rot = model(b.replace(positions=b.positions @ r.T, cell=r @ b.cell))
    add("rotation_energy", _rel(rot.energy, out.energy))
    add("rotation_forces", _rel(rot.forces, out.forces @ r.T))

    shift = torch.tensor([1.3, -0.7, 2.1], dtype=dtype)
    tr = model(b.replace(positions=b.positions + shift))
    add("translation_energy", _rel(tr.energy, out.energy))
    add("translation_forces", _rel(tr.forces, out.forces))

    perm = torch.randperm(n, generator=torch.Generator().manual_seed(2))
    pm = model(b.replace(positions=b.positions[perm], atomic_numbers=b.atomic_numbers[perm], graph_index=b.graph_index[perm]))
    add("permutation_energy", _rel(pm.energy, out.energy))
    add("permutation_forces", _rel(pm.forces, out.forces[perm]))

    gen = torch.Generator().manual_seed(3)
    k = torch.randint(-2, 3, (n, 3), generator=gen).to(dtype) * b.pbc[b.graph_index]
    moved = b.positions + torch.einsum("nij,nj->ni", b.cell[b.graph_index], k)
    ls = model(b.replace(positions=moved))
    add("lattice_shift_energy", _rel(ls.energy, out.energy))
    add("lattice_shift_forces", _rel(ls.forces, out.forces))
    return results


def assert_conforms(model: Model, dtype: torch.dtype = torch.float64) -> list[Result]:
    results = run_checks(model, dtype)
    failed = [f"{r.name}: error {r.error:.3e} > tol {r.tol:.1e}" for r in results if not r.ok]
    if failed:
        raise AssertionError("conformance failed: " + "; ".join(failed))
    return results
