"""Reciprocal lattice and k-vector grids for orthorhombic and triclinic cells; lattice vectors are the columns of cell (B,3,3)."""
from __future__ import annotations

import math
from typing import NamedTuple

import torch


class KGrid(NamedTuple):
    kvecs: torch.Tensor  # (B, M, 3)
    mask: torch.Tensor   # (B, M) True for real modes, False for padding


def reciprocal_lattice(cell: torch.Tensor) -> torch.Tensor:
    """Reciprocal vectors as columns: 2 pi inv(cell)^T."""
    return 2.0 * math.pi * torch.linalg.inv(cell).transpose(-1, -2)


@torch.no_grad()
def _select_modes(cell: torch.Tensor, k_cutoff: float, half_space: bool) -> tuple[torch.Tensor, torch.Tensor]:
    recip = reciprocal_lattice(cell)
    n_max = torch.floor(k_cutoff * cell.norm(dim=-2) / (2.0 * math.pi)).amax(dim=0).long().tolist()
    axes = [torch.arange(-n, n + 1, device=cell.device) for n in n_max]
    n_vec = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
    kvecs = torch.einsum("bij,mj->bmi", recip, n_vec.to(cell.dtype))
    k2 = (kvecs * kvecs).sum(-1)
    mask = (k2 > 0) & (k2 <= k_cutoff**2)
    if half_space:
        n0, n1, n2 = n_vec.unbind(-1)
        mask = mask & ((n0 > 0) | ((n0 == 0) & (n1 > 0)) | ((n0 == 0) & (n1 == 0) & (n2 > 0)))[None]
    order = torch.argsort((~mask).to(torch.uint8), dim=1, stable=True)
    idx = order[:, : int(mask.sum(1).amax())]
    return n_vec[idx].to(cell.dtype), torch.gather(mask, 1, idx)


def kvector_grid(cell: torch.Tensor, k_cutoff: float, half_space: bool = True) -> KGrid:
    """All k = G n with 0 < |k| <= k_cutoff; half_space keeps one of each +-k pair (weight 2 in sums). Differentiable in cell."""
    n_sel, mask = _select_modes(cell, k_cutoff, half_space)
    return KGrid(torch.einsum("bij,bmj->bmi", reciprocal_lattice(cell), n_sel), mask)
