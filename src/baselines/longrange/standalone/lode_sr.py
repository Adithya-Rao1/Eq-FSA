"""Short-range descriptor: species-resolved radial-angular density expansion within a cutoff and its power spectrum."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from baselines.longrange.standalone.lode_graph import image_pairs
from baselines.longrange.standalone.lode_sh import real_spherical_harmonics, sh_index


@dataclass(frozen=True)
class ShortRangeConfig:
    r_cut: float = 5.0
    n_radial: int = 6
    l_max: int = 3
    width: float | None = None  # radial Gaussian width, default the center spacing


def feature_dim(cfg: ShortRangeConfig, num_species: int) -> int:
    sn = num_species * cfg.n_radial
    return sn + (cfg.l_max + 1) * sn * (sn + 1) // 2


def density_coefficients(cfg: ShortRangeConfig, positions: Tensor, species: Tensor, graph_index: Tensor, cell: Tensor, pbc: Tensor, num_species: int) -> Tensor:
    """A[i,a,n,lm] = sum_{j in a} fc(r_ij) g_n(r_ij) Y_lm(r_ij hat), shape (N,S,n,(l_max+1)^2)."""
    i, j, vec = image_pairs(positions, graph_index, cell, pbc, cfg.r_cut)
    r = vec.norm(dim=-1)
    centers = torch.linspace(0.0, cfg.r_cut, cfg.n_radial, dtype=positions.dtype, device=positions.device)
    width = cfg.width if cfg.width is not None else cfg.r_cut / max(cfg.n_radial - 1, 1)
    radial = torch.exp(-0.5 * ((r[:, None] - centers) / width) ** 2) * (0.5 * (1.0 + torch.cos(math.pi * r / cfg.r_cut)))[:, None]
    ang = real_spherical_harmonics(vec / r[:, None], cfg.l_max)
    n_sh = ang.shape[-1]
    contrib = (radial[:, :, None] * ang[:, None, :]).reshape(len(r), -1)
    out = positions.new_zeros(positions.shape[0] * num_species, cfg.n_radial * n_sh).index_add(0, i * num_species + species[j], contrib)
    return out.view(positions.shape[0], num_species, cfg.n_radial, n_sh)


def power_spectrum(cfg: ShortRangeConfig, coeffs: Tensor) -> Tensor:
    """Radial spectrum A_00 and p_l[(a n),(b n')] = sum_m A_{a n l m} A_{b n' l m} / sqrt(2l+1) for (a n) <= (b n'), concatenated; (N,D)."""
    n_atoms, num_species, n_rad, _ = coeffs.shape
    sn = num_species * n_rad
    rows, cols = torch.triu_indices(sn, sn, device=coeffs.device)
    parts = [coeffs[..., sh_index(0, 0)].reshape(n_atoms, sn)]
    for l in range(cfg.l_max + 1):
        a_l = coeffs[..., sh_index(l, -l) : sh_index(l, l) + 1].reshape(n_atoms, sn, 2 * l + 1)
        gram = torch.einsum("iam,ibm->iab", a_l, a_l) / math.sqrt(2 * l + 1)
        parts.append(gram[:, rows, cols])
    return torch.cat(parts, dim=-1)
