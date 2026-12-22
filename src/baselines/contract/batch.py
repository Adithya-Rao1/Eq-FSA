"""Input batch and output record shared by every model that registers under the contract."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch
from torch import Tensor


@dataclass
class Batch:
    positions: Tensor  # (N,3)
    atomic_numbers: Tensor  # (N,)
    graph_index: Tensor  # (N,)
    cell: Tensor  # (B,3,3), lattice vectors as columns
    pbc: Tensor  # (B,3) bool
    charge: Tensor  # (B,) total charge

    @property
    def num_graphs(self) -> int:
        return int(self.cell.shape[0])

    def replace(self, **fields) -> "Batch":
        return Batch(**{**self.__dict__, **fields})

    def validate(self) -> "Batch":
        n, b = self.positions.shape[0], self.cell.shape[0]
        expected = {
            "positions": (n, 3), "atomic_numbers": (n,), "graph_index": (n,),
            "cell": (b, 3, 3), "pbc": (b, 3), "charge": (b,),
        }
        for name, shape in expected.items():
            got = tuple(getattr(self, name).shape)
            if got != shape:
                raise ValueError(f"Batch.{name} has shape {got}, expected {shape}")
        if self.pbc.dtype != torch.bool:
            raise ValueError(f"Batch.pbc must be bool, got {self.pbc.dtype}")
        if n and not (0 <= int(self.graph_index.min()) and int(self.graph_index.max()) < b):
            raise ValueError("Batch.graph_index values must lie in [0, B)")
        return self


@dataclass
class ModelOutput:
    energy: Tensor  # (B,)
    forces: Tensor  # (N,3)


Model = Callable[[Batch], ModelOutput]


def collate(structures: Sequence[dict], dtype: torch.dtype = torch.float64) -> Batch:
    """Stack dicts with keys positions, atomic_numbers, and optional cell, pbc, charge."""
    pos, z, gi, cell, pbc, q = [], [], [], [], [], []
    for g, s in enumerate(structures):
        p = torch.as_tensor(s["positions"], dtype=dtype)
        pos.append(p)
        z.append(torch.as_tensor(s["atomic_numbers"], dtype=torch.long))
        gi.append(torch.full((p.shape[0],), g, dtype=torch.long))
        cell.append(torch.as_tensor(s.get("cell", torch.zeros(3, 3)), dtype=dtype))
        pbc.append(torch.as_tensor(s.get("pbc", [False] * 3), dtype=torch.bool))
        q.append(float(s.get("charge", 0.0)))
    return Batch(
        positions=torch.cat(pos), atomic_numbers=torch.cat(z), graph_index=torch.cat(gi),
        cell=torch.stack(cell), pbc=torch.stack(pbc), charge=torch.tensor(q, dtype=dtype),
    ).validate()


def energy_and_forces(energy_fn: Callable[[Batch], Tensor], batch: Batch, sign: float = -1.0) -> ModelOutput:
    """Forces as sign times the autograd gradient of the energy; keeps the graph if positions already require grad."""
    leaf = batch.positions.requires_grad
    pos = batch.positions if leaf else batch.positions.detach().requires_grad_(True)
    energy = energy_fn(batch.replace(positions=pos))
    (grad,) = torch.autograd.grad(energy.sum(), pos, retain_graph=leaf, create_graph=leaf)
    return ModelOutput(energy=energy if leaf else energy.detach(), forces=sign * grad)
