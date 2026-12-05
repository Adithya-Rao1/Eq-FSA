"""k-space grid for the RSA / Eq-FSA long-range branches, following the official RSA EwaldPotentialTriclinic.
Unlike the official octant-only grid (n >= 0), negative and mixed-sign wave vectors are kept."""
from __future__ import annotations

import math
from typing import NamedTuple, Optional

import torch


class KSpace(NamedTuple):
    kvecs: torch.Tensor    # (B, M, 3)
    weights: torch.Tensor  # (B, M), sums to 1 per configuration, 0 where padded
    mask: torch.Tensor     # (B, M), True for real modes


def auto_sigma(r_cut: float, eps_real: float = 1e-3) -> float:
    alpha = math.sqrt(-math.log(eps_real)) / float(r_cut)
    return 1.0 / (math.sqrt(2.0) * alpha)


@torch.no_grad()
def select_kspace(
    V: torch.Tensor, r_cut: float, sigma: Optional[float] = None, n_max: Optional[int] = None,
    eps_real: float = 1e-3, eps_k: float = 1e-4, eps_mass: float = 1e-3,
) -> KSpace:
    """V: (B,3,3) cell, lattice vectors as COLUMNS (the repo convention, same as utils.pw_bases). sigma=None derives it from r_cut; n_max=None selects modes by weight mass,
    an int uses the fixed cube {-n_max..n_max}^3 with no cut."""
    B = V.shape[0]
    dtype, device = V.dtype, V.device
    recip = 2.0 * math.pi * torch.linalg.inv(V).transpose(-1, -2)
    sig = float(sigma) if sigma is not None else auto_sigma(r_cut, eps_real)
    alpha = 1.0 / (math.sqrt(2.0) * sig)
    k_max = 2.0 * alpha * math.sqrt(-math.log(eps_k))
    b_len = recip.norm(dim=-2)  # reciprocal vectors are the COLUMNS of recip, like the rest of the repo

    per_k, per_w = [], []
    for b in range(B):
        if n_max is None:
            extents = torch.ceil(k_max / b_len[b]).to(torch.long).tolist()
        else:
            extents = [int(n_max)] * 3
        axes = [torch.arange(-n, n + 1, device=device) for n in extents]
        n_vec = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3).to(dtype)
        kvec = n_vec @ recip[b].T
        k2 = (kvec * kvec).sum(dim=-1)
        nonzero = k2 > 1e-12
        kvec, k2 = kvec[nonzero], k2[nonzero]
        w = torch.exp(-0.5 * sig * sig * k2) / k2
        if n_max is None:
            order = torch.argsort(w, descending=True)
            cum = torch.cumsum(w[order].double(), dim=0)
            keep = int((cum < (1.0 - eps_mass) * cum[-1]).sum().item()) + 1
            # keep equal-weight shells whole, otherwise the set is not symmetric under k -> -k
            w_cut = w[order[keep - 1]]
            tol = 1e-4 if dtype == torch.float32 else 1e-9
            sel = w >= w_cut * (1.0 - tol)
            kvec, w = kvec[sel], w[sel]
        per_k.append(kvec)
        per_w.append(w / w.sum().clamp(min=1e-30))

    M = max(k.shape[0] for k in per_k)
    kvecs = torch.zeros(B, M, 3, dtype=dtype, device=device)
    weights = torch.zeros(B, M, dtype=dtype, device=device)
    mask = torch.zeros(B, M, dtype=torch.bool, device=device)
    for b in range(B):
        m = per_k[b].shape[0]
        kvecs[b, :m], weights[b, :m], mask[b, :m] = per_k[b], per_w[b], True
    return KSpace(kvecs, weights, mask)
