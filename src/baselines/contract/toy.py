"""Toy pair-potential model: reference implementation of the contract and the conformance fixture."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from baselines.contract.batch import Batch, ModelOutput, energy_and_forces
from baselines.contract.registry import register


class ToyPairModel(nn.Module):
    """Minimum-image Gaussian pair energy plus a charge term; force_sign=+1 builds a deliberately broken variant."""

    def __init__(self, force_sign: float = -1.0):
        super().__init__()
        self.force_sign = force_sign
        self.pair_weight = nn.Parameter(torch.linspace(0.5, 1.5, 100))
        self.charge_coef = nn.Parameter(torch.tensor(0.1))

    def energy(self, batch: Batch) -> Tensor:
        pos, gi = batch.positions, batch.graph_index
        periodic = batch.pbc.any(dim=1)
        cell = torch.where(periodic[:, None, None], batch.cell, torch.eye(3, dtype=pos.dtype)[None])
        inv = torch.linalg.inv(cell)[gi]
        frac = torch.einsum("ikl,ijl->ijk", inv, pos[None, :, :] - pos[:, None, :])
        frac = frac - torch.round(frac) * batch.pbc[gi][:, None, :]
        d2 = (torch.einsum("ikl,ijl->ijk", cell[gi], frac) ** 2).sum(-1)
        w = self.pair_weight[batch.atomic_numbers]
        same = (gi[:, None] == gi[None, :]) & ~torch.eye(len(gi), dtype=torch.bool)
        pair = torch.where(same, w[:, None] * w[None, :] * torch.exp(-d2), torch.zeros_like(d2)).sum(1) / 2
        per_graph = torch.zeros(batch.num_graphs, dtype=pos.dtype).index_add(0, gi, pair)
        return per_graph + self.charge_coef * batch.charge**2

    def forward(self, batch: Batch) -> ModelOutput:
        return energy_and_forces(self.energy, batch, sign=self.force_sign)


@register("toy_pair")
def build_toy_pair() -> ToyPairModel:
    return ToyPairModel()
