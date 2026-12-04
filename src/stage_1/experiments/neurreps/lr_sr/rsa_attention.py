from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from stage_1.experiments.neurreps.lr_sr.lr_kspace import KSpace, select_kspace
from utils.pw_bases import make_miller_indices, make_wavevectors


class RSAAttention(nn.Module):
    """
    Reciprocal-space attention
    With r_cut it uses select_kspace and no output norm; without it, the legacy fixed-sigma cube grid with RMSNorm (Experiment B).
    """

    def __init__(
        self, feature_dim: int, n_max: Optional[int] = None, sigma: Optional[float] = 5.0, hidden_dim: int = 128,
        r_cut: Optional[float] = None, out_norm: Optional[bool] = None,
        eps_real: float = 1e-3, eps_k: float = 1e-4, eps_mass: float = 1e-3,
    ):
        super().__init__()
        assert feature_dim % 2 == 0, "RSA's rotary encoding pairs channels, so feature_dim must be even"
        self.feature_dim = feature_dim
        self.n_max = n_max
        self.sigma = sigma
        self.r_cut = r_cut
        self.eps_real, self.eps_k, self.eps_mass = eps_real, eps_k, eps_mass
        if r_cut is None:
            assert n_max is not None and sigma is not None, "legacy mode needs n_max and sigma"
            self.register_buffer("miller_indices", make_miller_indices(n_max, dtype=torch.get_default_dtype()))

        self.qkv = nn.Linear(feature_dim, 3 * feature_dim, bias=False)
        self.act = nn.SiLU()
        self.scale_q = 1.0 / math.sqrt(feature_dim)
        use_norm = (r_cut is None) if out_norm is None else out_norm
        self.out_norm = nn.RMSNorm(feature_dim) if use_norm else None

    def _kspace(self, V: torch.Tensor, kspace: Optional[KSpace], B: int, ref: torch.Tensor):
        if kspace is not None:
            return kspace.kvecs.to(ref.dtype), kspace.weights.to(ref.dtype)
        if self.r_cut is not None:
            ks = select_kspace(V, self.r_cut, sigma=self.sigma, n_max=self.n_max,
                               eps_real=self.eps_real, eps_k=self.eps_k, eps_mass=self.eps_mass)
            return ks.kvecs.to(ref.dtype), ks.weights.to(ref.dtype)
        kvecs, indices, mode_mask = make_wavevectors(V, self.n_max, e_cutoff=None, indices=self.miller_indices)
        mode_mask_f = mode_mask.to(ref.dtype)
        if mode_mask_f.dim() == 1:
            mode_mask_f = mode_mask_f.unsqueeze(0).expand(B, -1)
        nonzero = (indices.abs().sum(dim=-1) > 0).unsqueeze(0).to(ref.device)
        active = (nonzero.expand(B, -1) & mode_mask_f.bool()).to(ref.dtype)
        k2 = (kvecs ** 2).sum(dim=-1)
        w_k = torch.exp(-k2 * (self.sigma ** 2) / 2.0) / k2.clamp(min=1e-12) * active
        w_k = w_k / w_k.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        return kvecs, w_k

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

        kvecs, w_k = self._kspace(V, kspace, B, x)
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

        update = update * m.unsqueeze(-1)
        if self.out_norm is not None:
            update = self.out_norm(update) * m.unsqueeze(-1)
        return update.unsqueeze(-1)
