"""Reciprocal-space attention add-on: linear-time RoPE-style attention over the k-vectors of the cell, gated into the node features."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from baselines.longrange.kernels.kvectors import kvector_grid, reciprocal_lattice

GAP_EPS = 1e-9


@dataclass(frozen=True)
class RSAConfig:
    hidden: int = 32  # query/key/value width
    k_cutoff: float = 1.0  # 1/A; modes with |k| <= k_cutoff, i.e. plane-wave energy k^2/2 <= k_cutoff^2/2
    n_rbf: int = 8
    spectral_hidden: int = 32
    box_min: float = 24.0  # A; non-periodic axes get at least this length
    box_pad: float = 12.0  # A; and at least the extent of the atoms plus this vacuum
    gate_bias: float = -2.0  # sigmoid(-2) ~ 0.12: starts mostly short-range
    use_charge: bool = True
    eps: float = 1e-6


class _SymEig(torch.autograd.Function):
    # eigh whose backward zeroes the 1/(w_j - w_i) terms of degenerate pairs instead of returning inf/nan
    @staticmethod
    def forward(ctx, a: Tensor):
        w, v = torch.linalg.eigh(a)
        ctx.save_for_backward(w, v)
        return w, v

    @staticmethod
    def backward(ctx, gw: Tensor, gv: Tensor):
        w, v = ctx.saved_tensors
        gap = w[..., None, :] - w[..., :, None]
        inv = torch.where(gap.abs() > GAP_EPS, 1.0 / torch.where(gap.abs() > GAP_EPS, gap, torch.ones_like(gap)), torch.zeros_like(gap))
        da = v @ (torch.diag_embed(gw) + inv * (v.mT @ gv)) @ v.mT
        return 0.5 * (da + da.mT)


def effective_cell(positions: Tensor, graph_index: Tensor, cell: Tensor, pbc: Tensor, box_min: float, box_pad: float) -> Tensor:
    """Cell (B,3,3, columns) with each non-periodic column replaced by a principal axis of the atoms, padded with vacuum.

    The axes are eigenvectors of the position covariance projected off the periodic span, ordered by eigenvalue, so the result is
    rotation covariant and translation and lattice-shift invariant.
    """
    free = ~pbc
    if not bool(free.any()):
        return cell
    n_graphs, dtype = cell.shape[0], cell.dtype
    cols = cell * pbc[:, None, :]
    gram = cols.mT @ cols + torch.diag_embed(free.to(dtype))
    p_per = cols @ torch.linalg.inv(gram) @ cols.mT
    count = torch.bincount(graph_index, minlength=n_graphs).clamp_min(1).to(dtype)
    centroid = positions.new_zeros(n_graphs, 3).index_add(0, graph_index, positions) / count[:, None]
    d = positions - centroid[graph_index]
    cov = positions.new_zeros(n_graphs, 3, 3).index_add(0, graph_index, d[:, :, None] * d[:, None, :])
    p_free = torch.eye(3, dtype=dtype, device=cell.device) - p_per
    cov = p_free @ cov @ p_free
    lam = (cov.diagonal(dim1=-2, dim2=-1).sum(-1) + 1.0).detach()  # pushes the periodic-span eigenvectors to the end
    _, axes = _SymEig.apply(cov + lam[:, None, None] * p_per)
    proj = torch.einsum("ni,nir->nr", d, axes[graph_index])
    top = proj.new_full((n_graphs, 3), -torch.inf).scatter_reduce(0, graph_index[:, None].expand(-1, 3), proj, "amax", include_self=False)
    bottom = proj.new_full((n_graphs, 3), torch.inf).scatter_reduce(0, graph_index[:, None].expand(-1, 3), proj, "amin", include_self=False)
    length = torch.clamp(top - bottom + box_pad, min=box_min)
    rank = (torch.cumsum(free.long(), dim=-1) - 1).clamp_min(0)
    padded = torch.gather(axes, 2, rank[:, None, :].expand(-1, 3, -1)) * torch.gather(length, 1, rank)[:, None, :]
    return torch.where(pbc[:, None, :], cell, padded)


def mode_grid(cell: Tensor, k_cutoff: float) -> tuple[Tensor, Tensor]:
    """k-vectors (B,M,3) with gradient to the cell, and the mask (B,M) of real modes; one of each +-k."""
    grid = kvector_grid(cell.detach(), k_cutoff)
    n = torch.round(torch.einsum("bji,bmj->bmi", cell.detach(), grid.kvecs) / (2.0 * math.pi))
    return torch.einsum("bij,bmj->bmi", reciprocal_lattice(cell), n), grid.mask


def _slots(graph_index: Tensor, n_graphs: int) -> tuple[Tensor, int]:
    order = torch.argsort(graph_index, stable=True)
    count = torch.bincount(graph_index, minlength=n_graphs)
    start = torch.cumsum(count, 0) - count
    slot = torch.empty_like(graph_index)
    slot[order] = torch.arange(graph_index.numel(), device=graph_index.device) - start[graph_index[order]]
    return slot, int(count.max())


def _dense(x: Tensor, graph_index: Tensor, slot: Tensor, n_graphs: int, n_max: int) -> Tensor:
    out = x.new_zeros((n_graphs, n_max) + tuple(x.shape[1:]))
    out[graph_index, slot] = x
    return out


def fourier_attention(q: Tensor, k: Tensor, v: Tensor, positions: Tensor, graph_index: Tensor, kvecs: Tensor, weights: Tensor, eps: float) -> Tensor:
    """out_m = sum_k sum_n (q_m . (w_k * k_n)) v_n cos(k.(r_m - r_n)) / (q_m . sum_n k_n), via one per-graph key-value cache per mode.

    q, k (N,d) positive features; v (N,dv); kvecs (B,M,3); weights (B,M,d) per-mode, per-channel (zero on padded modes).
    """
    n_graphs, n_modes, d = weights.shape
    phase = torch.einsum("nmc,nc->nm", kvecs[graph_index], positions)
    cos, sin = torch.cos(phase), torch.sin(phase)
    slot, n_max = _slots(graph_index, n_graphs)
    dense = lambda x: _dense(x, graph_index, slot, n_graphs, n_max)  # noqa: E731
    kv = dense((k[:, :, None] * v[:, None, :]).reshape(k.shape[0], -1))
    cache_cos = torch.bmm(dense(cos).mT, kv).view(n_graphs, n_modes, d, -1) * weights[..., None]
    cache_sin = torch.bmm(dense(sin).mT, kv).view(n_graphs, n_modes, d, -1) * weights[..., None]
    zc = dense((cos[:, :, None] * q[:, None, :]).reshape(q.shape[0], -1))
    zs = dense((sin[:, :, None] * q[:, None, :]).reshape(q.shape[0], -1))
    out = torch.bmm(zc, cache_cos.reshape(n_graphs, n_modes * d, -1)) + torch.bmm(zs, cache_sin.reshape(n_graphs, n_modes * d, -1))
    key_sum = k.new_zeros(n_graphs, d).index_add(0, graph_index, k)
    return out[graph_index, slot] / ((q * key_sum[graph_index]).sum(-1, keepdim=True) + eps)


class ReciprocalSpaceAttention(nn.Module):
    def __init__(self, n_features: int, cfg: RSAConfig = RSAConfig()):
        super().__init__()
        self.cfg, self.n_features, self.gate_on = cfg, n_features, True
        self.query, self.key, self.value = (nn.Linear(n_features, cfg.hidden) for _ in range(3))
        self.charge_value = nn.Linear(1, cfg.hidden, bias=False) if cfg.use_charge else None
        self.spectral = nn.Sequential(nn.Linear(cfg.n_rbf, cfg.spectral_hidden), nn.SiLU(), nn.Linear(cfg.spectral_hidden, cfg.hidden))
        self.log_scale = nn.Parameter(torch.zeros(()))
        self.norm = nn.LayerNorm(cfg.hidden)
        self.out = nn.Linear(cfg.hidden, n_features)
        self.gate = nn.Linear(2 * n_features, n_features)
        nn.init.constant_(self.gate.bias, cfg.gate_bias)
        self.register_buffer("rbf_center", torch.linspace(0.0, 1.0, cfg.n_rbf), persistent=False)

    def set_gate(self, on: bool) -> None:
        self.gate_on = on

    def spectral_weights(self, kvecs: Tensor, mask: Tensor) -> Tensor:
        """(B,M,hidden) learned filter of |k| times a smooth window that vanishes at k_cutoff; 2 for the dropped -k half."""
        x = kvecs.norm(dim=-1) / self.cfg.k_cutoff
        rbf = torch.exp(-(((x[..., None] - self.rbf_center) * self.cfg.n_rbf) ** 2))
        window = 0.5 * (1.0 + torch.cos(math.pi * x.clamp(max=1.0))) * mask
        return 2.0 * window[..., None] * F.softplus(self.spectral(rbf))

    def forward(self, node_feats: Tensor, positions: Tensor, graph_index: Tensor, cell: Tensor, pbc: Tensor, total_charge: Tensor) -> Tensor:
        if not self.gate_on:
            return torch.zeros_like(node_feats)
        cfg = self.cfg
        cell = effective_cell(positions, graph_index, cell, pbc, cfg.box_min, cfg.box_pad)
        kvecs, mask = mode_grid(cell, cfg.k_cutoff)
        q, k, v = F.elu(self.query(node_feats)) + 1.0, F.elu(self.key(node_feats)) + 1.0, self.value(node_feats)
        if self.charge_value is not None:
            count = torch.bincount(graph_index, minlength=cell.shape[0]).clamp_min(1).to(positions.dtype)
            v = v + self.charge_value((total_charge.to(positions.dtype) / count)[graph_index, None])
        attn = fourier_attention(q, k, v, positions, graph_index, kvecs, self.spectral_weights(kvecs, mask), cfg.eps)
        lr = self.out(F.silu(self.norm(torch.exp(self.log_scale) * attn)))
        gate = torch.sigmoid(self.gate(torch.cat([node_feats, lr], dim=-1)))
        return gate * (lr - node_feats)
