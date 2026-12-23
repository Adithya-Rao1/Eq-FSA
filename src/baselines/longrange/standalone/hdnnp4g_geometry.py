"""Padded per-graph layout, periodic image shifts and neighbor lists for the 4G-HDNNP."""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor


class Padded(NamedTuple):
    slot: Tensor  # (N,) position of each atom inside its graph
    mask: Tensor  # (B,n) True for real atoms
    n_max: int


class Neighbors(NamedTuple):
    index: Tensor  # (B,n,K) neighbor atom slot
    vec: Tensor  # (B,n,K,3) r_j + shift - r_i
    mask: Tensor  # (B,n,K)


def pad_layout(graph_index: Tensor, num_graphs: int) -> Padded:
    order = torch.argsort(graph_index, stable=True)
    counts = torch.bincount(graph_index, minlength=num_graphs)
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.empty_like(graph_index)
    slot[order] = torch.arange(len(graph_index), device=graph_index.device) - starts[graph_index[order]]
    n_max = int(counts.max()) if len(counts) else 0
    mask = torch.arange(n_max, device=graph_index.device)[None] < counts[:, None]
    return Padded(slot, mask, n_max)


def to_padded(x: Tensor, graph_index: Tensor, lay: Padded, num_graphs: int, fill: float = 0.0) -> Tensor:
    out = x.new_full((num_graphs, lay.n_max) + tuple(x.shape[1:]), fill)
    out[graph_index, lay.slot] = x
    return out


def from_padded(x: Tensor, graph_index: Tensor, lay: Padded) -> Tensor:
    return x[graph_index, lay.slot]


def safe_cell(cell: Tensor, pbc: Tensor) -> Tensor:
    return torch.where(pbc.any(-1)[:, None, None], cell, torch.eye(3, dtype=cell.dtype, device=cell.device)[None])


def wrap_positions(pos: Tensor, cell: Tensor, pbc: Tensor) -> Tensor:
    """Fold periodic axes into the cell; the integer shift carries no gradient."""
    cell = safe_cell(cell, pbc)
    frac = torch.einsum("bij,bnj->bni", torch.linalg.inv(cell), pos)
    shift = torch.floor(frac).detach() * pbc[:, None, :]
    return pos - torch.einsum("bij,bnj->bni", cell, shift)


@torch.no_grad()
def _axis_reach(cell: Tensor, pbc: Tensor, reach: float) -> list[int]:
    cell = safe_cell(cell, pbc)
    heights = 1.0 / torch.linalg.inv(cell).norm(dim=-1)
    per = torch.where(pbc, torch.ceil(reach / heights) + 1, torch.zeros_like(heights))
    return per.amax(dim=0).long().tolist()


def image_shifts(cell: Tensor, pbc: Tensor, reach: float) -> tuple[Tensor, Tensor, Tensor]:
    """Cartesian lattice shifts (B,S,3), validity (B,S) and the all-zero shift flag (S,); axes without pbc only keep n=0."""
    cell = safe_cell(cell, pbc)
    n_max = _axis_reach(cell, pbc, reach)
    axes = [torch.arange(-n, n + 1, device=cell.device) for n in n_max]
    n_vec = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
    valid = ((n_vec[None] == 0) | pbc[:, None, :]).all(-1)
    shifts = torch.einsum("bij,sj->bsi", cell, n_vec.to(cell.dtype))
    return shifts, valid, (n_vec == 0).all(-1)


def neighbor_tensors(pos: Tensor, mask: Tensor, cell: Tensor, pbc: Tensor, cutoff: float) -> Neighbors:
    """All neighbors within cutoff (images included) as a padded (B,n,K) list; vectors keep the position gradient."""
    pos = wrap_positions(pos, cell, pbc)
    shifts, valid, zero = image_shifts(cell, pbc, cutoff)
    b, n = mask.shape
    s = shifts.shape[1]
    with torch.no_grad():
        d = pos[:, None, :, None, :] - pos[:, :, None, None, :] + shifts[:, None, None]
        ok = (d * d).sum(-1) < cutoff**2
        eye = torch.eye(n, dtype=torch.bool, device=pos.device)[None, :, :, None] & zero[None, None, None]
        ok = ok & valid[:, None, None] & mask[:, :, None, None] & mask[:, None, :, None] & ~eye
        ok = ok.reshape(b, n, n * s)
        order = torch.argsort((~ok).to(torch.uint8), dim=-1, stable=True)
        k = max(int(ok.sum(-1).amax()), 1)
        sel = order[..., :k]
        nmask = torch.gather(ok, -1, sel)
        j, sh = sel // s, sel % s
    rows = torch.arange(b, device=pos.device)[:, None, None]
    pos_j, shift = pos[rows, j], shifts[rows, sh]
    vec = (pos_j + shift - pos[:, :, None]) * nmask[..., None]
    return Neighbors(j, vec, nmask)
