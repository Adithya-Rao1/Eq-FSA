"""Latent Ewald summation add-on: an MLP maps invariant node features to latent charges whose Gaussian-smeared Ewald energy is the long-range term."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from baselines.longrange.kernels import (
    EwaldConfig, ewald_self_energy, kvector_grid, reciprocal_lattice, structure_factor,
)

COULOMB_EV_ANGSTROM = 14.399645352  # e^2 / (4 pi eps0)


@dataclass(frozen=True)
class LesConfig:
    hidden: tuple[int, ...] = (32, 16)
    linear_skip: bool = True
    output_scale: float = 0.1
    sigma: float = 1.0
    dl: float = 2.0
    remove_self_interaction: bool = False
    coulomb_constant: float = COULOMB_EV_ANGSTROM
    enabled: bool = True


class ChargeMLP(nn.Module):
    # q_i = output_scale * (MLP(B_i) + W B_i), SiLU hidden layers
    def __init__(self, n_features: int, cfg: LesConfig):
        super().__init__()
        sizes = (n_features, *cfg.hidden)
        layers: list[nn.Module] = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            layers += [nn.Linear(n_in, n_out), nn.SiLU()]
        self.net = nn.Sequential(*layers, nn.Linear(sizes[-1], 1))
        self.skip = nn.Linear(n_features, 1) if cfg.linear_skip else None
        self.output_scale = cfg.output_scale

    def forward(self, node_feats: Tensor) -> Tensor:
        out = self.net(node_feats)
        if self.skip is not None:
            out = out + self.skip(node_feats)
        return self.output_scale * out.squeeze(-1)


def _subset(graph_mask: Tensor, graph_index: Tensor) -> tuple[Tensor, Tensor]:
    # atoms of the selected graphs and their graph ids renumbered 0..G-1
    new_id = torch.cumsum(graph_mask.long(), 0) - 1
    return graph_mask[graph_index], new_id[graph_index]


def _reciprocal_energy(q: Tensor, positions: Tensor, graph_index: Tensor, cell: Tensor, ew: EwaldConfig) -> Tensor:
    # the kernel grid is built without autograd, so k is rebuilt from the integer indices to keep d/d(cell) (stress)
    grid = kvector_grid(cell, ew.k_cutoff, ew.half_space)
    n = torch.round(torch.einsum("bij,bmi->bmj", cell.detach(), grid.kvecs) / (2.0 * math.pi))
    kvecs = torch.einsum("bij,bmj->bmi", reciprocal_lattice(cell), n)
    re, im = structure_factor(positions, q, graph_index, kvecs)
    k2 = (kvecs**2).sum(-1).clamp(min=1e-30)
    weight = torch.exp(-k2 / (4.0 * ew.alpha**2)) / k2 * grid.mask
    mult = 2.0 if ew.half_space else 1.0
    return ew.coulomb_constant * mult * (2.0 * math.pi / torch.linalg.det(cell).abs()) * (weight * (re**2 + im**2)).sum(-1)


def periodic_energy(q: Tensor, positions: Tensor, graph_index: Tensor, cell: Tensor, cfg: LesConfig) -> Tensor:
    """E = k_e (2 pi / V) sum_{k != 0, |k| < 2 pi / dl} exp(-sigma^2 k^2 / 2) / k^2 |S(k)|^2, minus the Gaussian self energy if requested; (B,)."""
    ew = EwaldConfig(alpha=1.0 / (math.sqrt(2.0) * cfg.sigma), k_cutoff=2.0 * math.pi / cfg.dl, coulomb_constant=cfg.coulomb_constant)
    energy = _reciprocal_energy(q, positions, graph_index, cell, ew)
    if cfg.remove_self_interaction:
        energy = energy + ewald_self_energy(q, graph_index, cell.shape[0], ew)
    return energy


def isolated_energy(q: Tensor, positions: Tensor, graph_index: Tensor, num_graphs: int, cfg: LesConfig) -> Tensor:
    """E = k_e / 2 sum_{i != j} q_i q_j erf(r_ij / (sqrt(2) sigma)) / r_ij, plus the Gaussian self energy k_e sum q_i^2 / (sigma sqrt(2 pi)) unless removed; (B,)."""
    n = positions.shape[0]
    diff = positions[:, None] - positions[None]
    pair = (graph_index[:, None] == graph_index[None]) & ~torch.eye(n, dtype=torch.bool, device=positions.device)
    r = torch.sqrt(torch.where(pair, (diff * diff).sum(-1), torch.ones_like(diff[..., 0])))
    pair_energy = torch.where(pair, q[:, None] * q[None] * torch.erf(r / (math.sqrt(2.0) * cfg.sigma)) / r, torch.zeros_like(r))
    energy = 0.5 * cfg.coulomb_constant * positions.new_zeros(num_graphs).index_add(0, graph_index, pair_energy.sum(1))
    if not cfg.remove_self_interaction:
        q2 = q.new_zeros(num_graphs).index_add(0, graph_index, q * q)
        energy = energy + cfg.coulomb_constant * q2 / (cfg.sigma * math.sqrt(2.0 * math.pi))
    return energy


class LatentEwald(nn.Module):
    # No charge labels, no neutrality constraint (k = 0 is dropped), total_charge is accepted and ignored. Graphs with any pbc axis use the 3D Ewald sum, others the direct sum.
    def __init__(self, n_features: int, cfg: LesConfig | None = None):
        super().__init__()
        self.cfg = cfg or LesConfig()
        self.charges = ChargeMLP(n_features, self.cfg)
        self.enabled = self.cfg.enabled

    def latent_charges(self, node_feats: Tensor) -> Tensor:
        return self.charges(node_feats)

    def forward(self, node_feats: Tensor, positions: Tensor, graph_index: Tensor, cell: Tensor, pbc: Tensor, total_charge: Tensor) -> Tensor:
        num_graphs = cell.shape[0]
        if not self.enabled:
            return positions.new_zeros(num_graphs)
        q = self.charges(node_feats).to(positions.dtype)
        periodic = pbc.any(-1)
        energy = positions.new_zeros(num_graphs)
        if bool(periodic.any()):
            atoms, gid = _subset(periodic, graph_index)
            e_per = periodic_energy(q[atoms], positions[atoms], gid[atoms], cell[periodic], self.cfg)
            energy = energy.index_add(0, torch.nonzero(periodic).squeeze(-1), e_per)
        if not bool(periodic.all()):
            atoms, gid = _subset(~periodic, graph_index)
            e_iso = isolated_energy(q[atoms], positions[atoms], gid[atoms], int((~periodic).sum()), self.cfg)
            energy = energy.index_add(0, torch.nonzero(~periodic).squeeze(-1), e_iso)
        return energy
