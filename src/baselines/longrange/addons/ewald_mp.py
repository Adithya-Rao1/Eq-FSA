"""Ewald message passing add-on: learned Fourier-space filters on the structure factor of atom features, back-transformed to per-atom updates."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from baselines.longrange.kernels.kvectors import kvector_grid


@dataclass(frozen=True)
class EwaldMPConfig:
    k_cutoff: float = 1.5
    n_rbf: int = 16
    n_shells: int = 32
    enabled: bool = True


class EwaldMP(nn.Module):
    # Periodic graphs: M_i = (1/V) sum_k Re[exp(ik.x_i) s_k] Phi(|k|), s_k = sum_j h_j exp(-ik.x_j).
    # Non-periodic graphs: continuum limit, the orientation average of the k-sum, <exp(ik.r)> = sinc(|k| r), M_i = sum_j h_j int d^3k/(2 pi)^3 Phi sinc.
    def __init__(self, n_features: int, cfg: EwaldMPConfig = EwaldMPConfig()):
        super().__init__()
        self.n_features = n_features
        self.cfg = cfg
        self.enabled = cfg.enabled
        self.pre = nn.Sequential(nn.Linear(n_features, n_features, bias=False), nn.SiLU(), nn.Linear(n_features, n_features, bias=False))
        self.filter = nn.Linear(cfg.n_rbf, n_features, bias=False)
        self.post = nn.Sequential(nn.Linear(n_features, n_features, bias=False), nn.SiLU(), nn.Linear(n_features, n_features, bias=False))
        centers = torch.linspace(0.0, cfg.k_cutoff, cfg.n_rbf)
        self.register_buffer("rbf_centers", centers, persistent=False)
        self.rbf_gamma = 0.5 / float(centers[1] - centers[0]) ** 2
        dk = cfg.k_cutoff / cfg.n_shells
        shells = (torch.arange(cfg.n_shells) + 0.5) * dk
        self.register_buffer("shell_k", shells, persistent=False)
        self.register_buffer("shell_weight", shells**2 * dk / (2.0 * math.pi**2), persistent=False)

    def rbf_filter(self, k_abs: Tensor) -> Tensor:
        phi = torch.exp(-self.rbf_gamma * (k_abs[..., None] - self.rbf_centers) ** 2)
        return self.filter(phi)

    def forward(self, node_feats: Tensor, positions: Tensor, graph_index: Tensor, cell: Tensor, pbc: Tensor, total_charge: Tensor) -> Tensor:
        if not self.enabled:
            return torch.zeros_like(node_feats)
        h = node_feats + self.pre(node_feats)
        periodic = pbc.all(dim=-1)
        atom_periodic = periodic[graph_index]
        out = torch.zeros_like(h)
        if bool(atom_periodic.any()):
            gmap = torch.cumsum(periodic.long(), 0) - 1
            msg = self._periodic(h[atom_periodic], positions[atom_periodic], gmap[graph_index[atom_periodic]], cell[periodic].to(h.dtype))
            out = out.masked_scatter(atom_periodic[:, None], msg)
        if bool((~atom_periodic).any()):
            sel = ~atom_periodic
            out = out.masked_scatter(sel[:, None], self._aperiodic(h[sel], positions[sel], graph_index[sel]))
        return self.post(out)

    def _periodic(self, h: Tensor, pos: Tensor, g: Tensor, cell: Tensor) -> Tensor:
        grid = kvector_grid(cell.detach(), self.cfg.k_cutoff)
        kvecs = grid.kvecs.to(pos.dtype)
        phase = torch.einsum("nmc,nc->nm", kvecs[g], pos)
        cos, sin = torch.cos(phase), torch.sin(phase)
        n_graphs = cell.shape[0]
        sf_re = h.new_zeros(n_graphs, kvecs.shape[1], h.shape[-1]).index_add_(0, g, cos[..., None] * h[:, None, :])
        sf_im = h.new_zeros(n_graphs, kvecs.shape[1], h.shape[-1]).index_add_(0, g, sin[..., None] * h[:, None, :])
        weight = 2.0 * grid.mask.to(h.dtype)[..., None] * self.rbf_filter(kvecs.norm(dim=-1))  # +-k pairs carry weight 2
        volume = torch.linalg.det(cell).abs()
        return ((cos[..., None] * sf_re[g] + sin[..., None] * sf_im[g]) * weight[g]).sum(1) / volume[g, None]

    def _aperiodic(self, h: Tensor, pos: Tensor, g: Tensor) -> Tensor:
        n = pos.shape[0]
        pair = (g[:, None] == g[None, :]) & ~torch.eye(n, dtype=torch.bool, device=pos.device)
        dist = torch.sqrt(torch.where(pair, ((pos[:, None] - pos[None]) ** 2).sum(-1), 1.0))
        kern = torch.sinc(self.shell_k * dist[..., None] / math.pi) * pair[..., None]
        shell = torch.einsum("ijq,jf->iqf", kern, h) + h[:, None, :]  # j = i term has sinc(0) = 1
        filt = self.rbf_filter(self.shell_k) * self.shell_weight[:, None]
        return torch.einsum("iqf,qf->if", shell, filt)
