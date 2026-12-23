"""Ewald sums for fully periodic cells: real-space, reciprocal-space and self/background energies per graph."""
from __future__ import annotations

import math

import torch

from .config import EwaldConfig, resolve_ewald
from .kvectors import kvector_grid, reciprocal_lattice
from .structure_factor import structure_factor


def ewald_reciprocal_energy(
    positions: torch.Tensor, charges: torch.Tensor, graph_index: torch.Tensor, cell: torch.Tensor, cfg: EwaldConfig
) -> torch.Tensor:
    """E = k_e (2 pi / V) sum_{k!=0} exp(-k^2 / 4 alpha^2) / k^2 |S(k)|^2, shape (B,)."""
    cfg = resolve_ewald(cfg)
    grid = kvector_grid(cell, cfg.k_cutoff, cfg.half_space)
    re, im = structure_factor(positions, charges, graph_index, grid.kvecs)
    k2 = (grid.kvecs**2).sum(-1).clamp(min=1e-30)
    weight = torch.exp(-k2 / (4.0 * cfg.alpha**2)) / k2 * grid.mask
    volume = torch.linalg.det(cell).abs()
    mult = 2.0 if cfg.half_space else 1.0
    return cfg.coulomb_constant * mult * (2.0 * math.pi / volume) * (weight * (re**2 + im**2)).sum(-1)


def ewald_real_energy(
    positions: torch.Tensor, charges: torch.Tensor, graph_index: torch.Tensor, cell: torch.Tensor, cfg: EwaldConfig
) -> torch.Tensor:
    """E = k_e / 2 sum_{i,j,n}' q_i q_j erfc(alpha r) / r over periodic images with r < r_cut, shape (B,)."""
    cfg = resolve_ewald(cfg)
    cell_n = cell[graph_index]
    inv_n = torch.linalg.inv(cell_n)
    frac = torch.einsum("nij,nj->ni", inv_n, positions)
    pos = positions - torch.einsum("nij,nj->ni", cell_n, torch.floor(frac).detach())

    heights = 2.0 * math.pi / reciprocal_lattice(cell).norm(dim=-2)
    n_max = (torch.ceil(cfg.r_cut / heights) + 1).amax(dim=0).long().tolist()
    axes = [torch.arange(-n, n + 1, device=cell.device) for n in n_max]
    n_vec = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3).to(cell.dtype)
    shift = torch.einsum("nij,sj->nsi", cell_n, n_vec)

    # d[i,j,s] = r_j - r_i + shift_s, evaluated for every same-graph pair
    d = (pos[None, :, None, :] - pos[:, None, None, :]) + shift[:, None]
    r2 = (d * d).sum(-1)
    same = graph_index[:, None] == graph_index[None, :]
    self_image = torch.eye(len(pos), dtype=torch.bool, device=pos.device)[..., None] & (n_vec == 0).all(-1)
    pair = same[..., None] & ~self_image & (r2 < cfg.r_cut**2)
    r = torch.sqrt(torch.where(pair, r2, torch.ones_like(r2)))
    qq = charges[:, None, None] * charges[None, :, None]
    e_pair = torch.where(pair, qq * torch.erfc(cfg.alpha * r) / r, torch.zeros_like(r))
    out = positions.new_zeros(cell.shape[0])
    out.index_add_(0, graph_index, e_pair.sum((1, 2)))
    return 0.5 * cfg.coulomb_constant * out


def ewald_self_energy(charges: torch.Tensor, graph_index: torch.Tensor, num_graphs: int, cfg: EwaldConfig) -> torch.Tensor:
    """E = -k_e alpha / sqrt(pi) sum_i q_i^2, shape (B,)."""
    cfg = resolve_ewald(cfg)
    q2 = charges.new_zeros(num_graphs).index_add_(0, graph_index, charges**2)
    return -cfg.coulomb_constant * cfg.alpha / math.sqrt(math.pi) * q2


def ewald_net_charge_energy(
    charges: torch.Tensor, graph_index: torch.Tensor, cell: torch.Tensor, cfg: EwaldConfig
) -> torch.Tensor:
    """Neutralizing-background term E = -k_e pi Q^2 / (2 alpha^2 V), shape (B,)."""
    cfg = resolve_ewald(cfg)
    total = charges.new_zeros(cell.shape[0]).index_add_(0, graph_index, charges)
    volume = torch.linalg.det(cell).abs()
    return -cfg.coulomb_constant * math.pi * total**2 / (2.0 * cfg.alpha**2 * volume)


def ewald_energy(
    positions: torch.Tensor, charges: torch.Tensor, graph_index: torch.Tensor, cell: torch.Tensor, cfg: EwaldConfig
) -> torch.Tensor:
    """Total Coulomb energy per graph (B,) of the periodic charge set with tin-foil boundary conditions."""
    cfg = resolve_ewald(cfg)
    return (
        ewald_real_energy(positions, charges, graph_index, cell, cfg)
        + ewald_reciprocal_energy(positions, charges, graph_index, cell, cfg)
        + ewald_self_energy(charges, graph_index, cell.shape[0], cfg)
        + ewald_net_charge_energy(charges, graph_index, cell, cfg)
    )
