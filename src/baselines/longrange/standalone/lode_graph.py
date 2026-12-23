"""Batch index helpers: same-graph atom pairs, periodic-image pairs within a cutoff, padded per-graph layout."""
from __future__ import annotations

import math

import torch
from torch import Tensor


def graph_pairs(graph_index: Tensor) -> tuple[Tensor, Tensor]:
    """All ordered pairs (i, j), i != j, of atoms in the same graph."""
    same = graph_index[:, None] == graph_index[None, :]
    same.fill_diagonal_(False)
    i, j = torch.nonzero(same, as_tuple=True)
    return i, j


def image_pairs(positions: Tensor, graph_index: Tensor, cell: Tensor, pbc: Tensor, r_cut: float) -> tuple[Tensor, Tensor, Tensor]:
    """Directed pairs (i, j, vec = r_j + shift - r_i) with 0 < |vec| < r_cut; images only along periodic axes; vec is differentiable in positions."""
    periodic = pbc.any(dim=1)
    safe = torch.where(periodic[:, None, None], cell, torch.eye(3, dtype=cell.dtype, device=cell.device))
    heights = 2.0 * math.pi / (2.0 * math.pi * torch.linalg.inv(safe).transpose(-1, -2)).norm(dim=-2)
    reach = torch.ceil(r_cut / heights).clamp(min=1) * pbc  # (B,3) images needed per periodic axis
    n_max = reach.amax(dim=0).long().tolist()
    axes = [torch.arange(-n, n + 1, device=cell.device) for n in n_max]
    n_vec = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)  # (T,3)
    allowed = ((n_vec[None] == 0) | pbc[:, None, :]).all(-1)  # (B,T): no images along open axes
    shift = torch.einsum("bij,tj->bti", cell.to(positions.dtype), n_vec.to(positions.dtype))
    cell_n, g_all = safe[graph_index].to(positions.dtype), graph_index
    cell_shift = torch.floor(torch.einsum("nij,nj->ni", torch.linalg.inv(cell_n), positions.detach())) * pbc[g_all]
    positions = positions - torch.einsum("nij,nj->ni", cell_n, cell_shift)  # wrap into the cell so a fixed image range suffices
    i, j = torch.nonzero(graph_index[:, None] == graph_index[None, :], as_tuple=True)
    g = graph_index[i]
    vec = positions[j][:, None, :] - positions[i][:, None, :] + shift[g]  # (P,T,3)
    r2 = (vec * vec).sum(-1)
    keep = allowed[g] & (r2 < r_cut**2) & (r2 > 0)
    p, t = torch.nonzero(keep, as_tuple=True)
    return i[p], j[p], vec[p, t]


def pad_slots(graph_index: Tensor, num_graphs: int) -> tuple[Tensor, int]:
    """Slot of every atom inside its graph for a (B, N_max) padded layout, and N_max; atoms may arrive in any order."""
    order = torch.argsort(graph_index, stable=True)
    counts = torch.bincount(graph_index, minlength=num_graphs)
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.empty_like(graph_index)
    slot[order] = torch.arange(len(graph_index), device=graph_index.device) - starts[graph_index[order]]
    return slot, int(counts.amax())
