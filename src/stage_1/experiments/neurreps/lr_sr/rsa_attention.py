from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from stage_1.experiments.neurreps.lr_sr.lr_kspace import KSpace, select_kspace


class RSAAttention(nn.Module):
    """Reciprocal-space attention with the same core as the official rfhari/reciprocal_space_attention, evaluated without the (B,N,M,C) tensors.
    The k grid comes from select_kspace (sigma=None derives it from r_cut); there is no output norm."""

    def __init__(
        self, feature_dim: int, r_cut: float, sigma: Optional[float] = None, n_max: Optional[int] = None,
        eps_real: float = 1e-3, eps_k: float = 1e-4, eps_mass: float = 1e-3,
    ):
        super().__init__()
        assert feature_dim % 2 == 0, "RSA's rotary encoding pairs channels, so feature_dim must be even"
        self.feature_dim = feature_dim
        self.r_cut, self.sigma, self.n_max = r_cut, sigma, n_max
        self.eps_real, self.eps_k, self.eps_mass = eps_real, eps_k, eps_mass
        self.qkv = nn.Linear(feature_dim, 3 * feature_dim, bias=False)
        self.act = nn.SiLU()
        self.scale_q = 1.0 / math.sqrt(feature_dim)

    def _kspace(self, V: torch.Tensor, kspace: Optional[KSpace], ref: torch.Tensor):
        if kspace is None:
            kspace = select_kspace(V, self.r_cut, sigma=self.sigma, n_max=self.n_max,
                                   eps_real=self.eps_real, eps_k=self.eps_k, eps_mass=self.eps_mass)
        return kspace.kvecs.to(ref.dtype), kspace.weights.to(ref.dtype)

    def forward(
        self, f_in0: torch.Tensor, x: torch.Tensor, node_mask: torch.Tensor, V: torch.Tensor,
        kspace: Optional[KSpace] = None,
    ) -> torch.Tensor:
        B, N, C, _ = f_in0.shape
        m = node_mask.to(x.dtype)
        h = f_in0.squeeze(-1)

        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = self.act(q) * m.unsqueeze(-1)
        k = self.act(k) * m.unsqueeze(-1)

        kvecs, w_k = self._kspace(V, kspace, x)
        phase = torch.einsum("bni,bmi->bnm", x, kvecs)
        cos, sin = phase.cos(), phase.sin()

        qa, qb = q[..., 0::2], q[..., 1::2]
        ka, kb = k[..., 0::2], k[..., 1::2]
        kav = torch.einsum("bnp,bnd,bn->bnpd", ka, v, m)
        kbv = torch.einsum("bnp,bnd,bn->bnpd", kb, v, m)
        kv_a = torch.einsum("bnm,bnpd->bmpd", cos, kav) - torch.einsum("bnm,bnpd->bmpd", sin, kbv)
        kv_b = torch.einsum("bnm,bnpd->bmpd", sin, kav) + torch.einsum("bnm,bnpd->bmpd", cos, kbv)
        wa, wb = kv_a * w_k[:, :, None, None], kv_b * w_k[:, :, None, None]
        # rotation is orthogonal, so it moves from q onto kv
        ta = torch.einsum("bnm,bmpd->bnpd", cos, wa) + torch.einsum("bnm,bmpd->bnpd", sin, wb)
        tb = torch.einsum("bnm,bmpd->bnpd", cos, wb) - torch.einsum("bnm,bmpd->bnpd", sin, wa)
        update = (torch.einsum("bnp,bnpd->bnd", qa, ta) + torch.einsum("bnp,bnpd->bnd", qb, tb)) * self.scale_q

        return (update * m.unsqueeze(-1)).unsqueeze(-1)
