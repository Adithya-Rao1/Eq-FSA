"""Behler-Parrinello atom-centered symmetry functions: radial G2 and angular G3 (narrow) or G4 (wide), resolved by neighbor species."""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .hdnnp4g_geometry import Neighbors


@dataclass(frozen=True)
class SymmetryConfig:
    r_cut: float = 5.0
    radial_eta: tuple[float, ...] = (0.01, 0.05, 0.15, 0.4, 1.0)
    radial_rs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    angular_eta: tuple[float, ...] = (0.01, 0.01, 0.01, 0.01, 0.08, 0.08, 0.08, 0.08)
    angular_zeta: tuple[float, ...] = (1.0, 1.0, 4.0, 4.0, 1.0, 1.0, 4.0, 4.0)
    angular_lambda: tuple[float, ...] = (1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0)
    narrow: bool = True  # G3 with the r_jk term; False gives G4 without it


def num_features(cfg: SymmetryConfig, n_species: int) -> int:
    return n_species * len(cfg.radial_eta) + n_species * (n_species + 1) // 2 * len(cfg.angular_eta)


def cutoff_function(r: Tensor, r_cut: float) -> Tensor:
    return torch.where(r < r_cut, 0.5 * (torch.cos(math.pi * r / r_cut) + 1.0), torch.zeros_like(r))


@functools.lru_cache(maxsize=None)
def _const(values: tuple, dtype: torch.dtype, device: torch.device) -> Tensor:
    return torch.tensor(values, dtype=dtype, device=device)


def _radial(r: Tensor, nbr_mask: Tensor, onehot: Tensor, cfg: SymmetryConfig) -> Tensor:
    eta, rs = (_const(v, r.dtype, r.device) for v in (cfg.radial_eta, cfg.radial_rs))
    val = torch.exp(-eta * (r[..., None] - rs) ** 2) * (cutoff_function(r, cfg.r_cut) * nbr_mask)[..., None]
    return torch.einsum("bnkp,bnks->bnsp", val, onehot).flatten(2)


def _angular(vec: Tensor, r: Tensor, nbr_mask: Tensor, onehot: Tensor, cfg: SymmetryConfig) -> Tensor:
    eta, zeta, lam = (_const(v, r.dtype, r.device) for v in (cfg.angular_eta, cfg.angular_zeta, cfg.angular_lambda))
    k = r.shape[-1]
    r_safe = torch.where(nbr_mask, r, torch.ones_like(r))
    cos = torch.einsum("bnkc,bnlc->bnkl", vec, vec) / (r_safe[..., :, None] * r_safe[..., None, :])
    pair_ok = nbr_mask[..., :, None] & nbr_mask[..., None, :] & ~torch.eye(k, dtype=torch.bool, device=r.device)
    rjk2 = ((vec[..., :, None, :] - vec[..., None, :, :]) ** 2).sum(-1)
    fc = cutoff_function(r, cfg.r_cut) * nbr_mask
    fcc = fc[..., :, None] * fc[..., None, :]
    sq = r[..., :, None] ** 2 + r[..., None, :] ** 2
    if cfg.narrow:
        sq = sq + rjk2
        fcc = fcc * cutoff_function(torch.sqrt(torch.where(pair_ok, rjk2, torch.ones_like(rjk2))), cfg.r_cut)
    base = torch.clamp(1.0 + lam * cos[..., None], min=0.0)
    val = 2.0 ** (1.0 - zeta) * base**zeta * torch.exp(-eta * sq[..., None]) * (fcc * pair_ok)[..., None]
    t = torch.einsum("bnkla,bnks,bnlt->bnsta", val, onehot, onehot)
    s = onehot.shape[-1]
    iu = torch.triu_indices(s, s, device=r.device)
    sym = t[:, :, iu[0], iu[1]]
    diag = (iu[0] == iu[1]).to(r.dtype)[None, None, :, None]
    return (sym * torch.where(diag > 0, 0.5, 1.0)).flatten(2)


def symmetry_functions(nbr: Neighbors, species: Tensor, cfg: SymmetryConfig, n_species: int) -> Tensor:
    """species (B,n) holds species indices; returns (B,n,F) with radial blocks first, then angular pairs s1<=s2."""
    b = species.shape[0]
    rows = torch.arange(b, device=species.device)[:, None, None]
    onehot = torch.nn.functional.one_hot(species[rows, nbr.index], n_species).to(nbr.vec.dtype) * nbr.mask[..., None]
    r2 = (nbr.vec**2).sum(-1)
    r = torch.sqrt(torch.where(nbr.mask, r2, torch.ones_like(r2))) * nbr.mask
    return torch.cat([_radial(r, nbr.mask, onehot, cfg), _angular(nbr.vec, r, nbr.mask, onehot, cfg)], dim=-1)
