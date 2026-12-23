"""Charge equilibration of Gaussian charges: Coulomb matrices (direct and Ewald) and the batched total-charge-constrained solve."""
from __future__ import annotations

import math

import torch
from torch import Tensor

from baselines.longrange.kernels import EwaldConfig, kvector_grid, resolve_ewald

from .hdnnp4g_geometry import image_shifts, safe_cell, wrap_positions

COULOMB_EV_ANGSTROM = 14.399645478  # e^2 / (4 pi eps0) in eV A (CODATA 2018)
SQRT_PI = math.sqrt(math.pi)


def gaussian_pair_matrix(pos: Tensor, mask: Tensor, sigma: Tensor, k_e: float = COULOMB_EV_ANGSTROM) -> Tensor:
    """M_ij = k_e erf(r_ij / (sqrt2 gamma_ij)) / r_ij, M_ii = k_e / (sigma_i sqrt(pi)); E_elec = q^T M q / 2."""
    d2 = ((pos[:, :, None] - pos[:, None]) ** 2).sum(-1)
    pair = mask[:, :, None] & mask[:, None, :] & ~torch.eye(mask.shape[1], dtype=torch.bool, device=mask.device)
    r = torch.sqrt(torch.where(pair, d2, torch.ones_like(d2)))
    gamma2 = sigma[:, :, None] ** 2 + sigma[:, None] ** 2
    off = torch.where(pair, torch.erf(r / torch.sqrt(2.0 * gamma2)) / r, torch.zeros_like(r))
    diag = torch.diag_embed(torch.where(mask, 1.0 / (sigma * SQRT_PI), torch.zeros_like(sigma)))
    return k_e * (off + diag)


def ewald_gaussian_matrix(
    pos: Tensor, mask: Tensor, sigma: Tensor | None, cell: Tensor, cfg: EwaldConfig, k_e: float = COULOMB_EV_ANGSTROM
) -> Tensor:
    """Periodic M for tin-foil Ewald; sigma=None gives point charges (q^T M q / 2 equals ewald_energy), otherwise Gaussian charges.

    Gaussian energy = point-charge Ewald - sum' q_i q_j erfc(r / (sqrt2 gamma_ij)) / (2 r) + sum_i q_i^2 / (2 sigma_i sqrt(pi)).
    """
    cfg = resolve_ewald(cfg)
    alpha, b, n = cfg.alpha, mask.shape[0], mask.shape[1]
    full = torch.ones(b, 3, dtype=torch.bool, device=pos.device)
    pos = wrap_positions(pos, cell, full)
    pm = mask[:, :, None] & mask[:, None, :]

    shifts, _, zero = image_shifts(cell, full, cfg.r_cut)
    d = pos[:, None, :, None] - pos[:, :, None, None] + shifts[:, None, None]
    r2 = (d * d).sum(-1)
    pair = pm[..., None] & (r2 < cfg.r_cut**2) & ~(torch.eye(n, dtype=torch.bool, device=pos.device)[None, :, :, None] & zero)
    r = torch.sqrt(torch.where(pair, r2, torch.ones_like(r2)))
    kernel = torch.erfc(alpha * r)
    if sigma is not None:
        a = torch.sqrt(2.0 * (sigma[:, :, None] ** 2 + sigma[:, None] ** 2))[..., None]
        kernel = kernel - torch.erfc(r / a)
    real = torch.where(pair, kernel / r, torch.zeros_like(r)).sum(-1)

    grid = kvector_grid(cell, cfg.k_cutoff, cfg.half_space)
    k2 = (grid.kvecs**2).sum(-1).clamp(min=1e-30)
    w = torch.exp(-k2 / (4.0 * alpha**2)) / k2 * grid.mask
    phase = torch.einsum("bnc,bmc->bnm", pos, grid.kvecs)
    cs, sn = torch.cos(phase), torch.sin(phase)
    volume = torch.linalg.det(cell).abs()
    mult = 2.0 if cfg.half_space else 1.0
    recip = mult * (4.0 * math.pi / volume)[:, None, None] * (
        torch.einsum("bnm,bm,bpm->bnp", cs, w, cs) + torch.einsum("bnm,bm,bpm->bnp", sn, w, sn)
    )
    background = -math.pi / (alpha**2 * volume)[:, None, None]
    self_term = -2.0 * alpha / SQRT_PI + (0.0 if sigma is None else 1.0 / (sigma * SQRT_PI))
    m = real + recip + background + torch.diag_embed(self_term * torch.ones_like(pos[..., 0]))
    return k_e * m * pm


def coulomb_matrix(pos: Tensor, mask: Tensor, sigma: Tensor, cell: Tensor, pbc: Tensor, cfg: EwaldConfig) -> Tensor:
    """Direct Gaussian matrix for molecules, Ewald for graphs with any pbc axis (the full cell is then treated as periodic)."""
    m = gaussian_pair_matrix(pos, mask, sigma, cfg.coulomb_constant)
    periodic = pbc.any(-1)
    if bool(periodic.any()):
        idx = torch.nonzero(periodic)[:, 0]
        m = m.index_put((idx,), ewald_gaussian_matrix(pos[idx], mask[idx], sigma[idx], safe_cell(cell, pbc)[idx], cfg, cfg.coulomb_constant))
    return m


def solve_qeq(coulomb: Tensor, hardness: Tensor, chi: Tensor, mask: Tensor, total_charge: Tensor) -> Tensor:
    """Charges q (B,n) minimizing sum_i chi_i q_i + J_i q_i^2 / 2 + E_elec subject to sum_i q_i = Q_tot (Lagrange multiplier)."""
    b, n = mask.shape
    diag = torch.diag_embed(torch.where(mask, hardness, torch.ones_like(hardness)))
    top = torch.cat([coulomb + diag, mask.to(chi.dtype)[..., None]], dim=-1)
    bottom = torch.cat([mask.to(chi.dtype), torch.zeros(b, 1, dtype=chi.dtype, device=chi.device)], dim=-1)[:, None]
    rhs = torch.cat([-chi * mask, total_charge[:, None]], dim=-1)
    return torch.linalg.solve(torch.cat([top, bottom], dim=1), rhs)[:, :n]


def electrostatic_energy(coulomb: Tensor, q: Tensor) -> Tensor:
    return 0.5 * torch.einsum("bi,bij,bj->b", q, coulomb, q)
