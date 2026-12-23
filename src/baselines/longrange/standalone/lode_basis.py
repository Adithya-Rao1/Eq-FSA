"""Orthonormal Gaussian-type radial basis of the LODE expansion and its spherical-Bessel transform I_n(k) on a table."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class RadialConfig:
    n_radial: int = 4
    radius: float = 4.0
    n_quad: int = 1024
    table_size: int = 16384
    table_chunk: int = 512


def gto_sigmas(n_radial: int, radius: float) -> np.ndarray:
    """sigma_0 = r0 / N, sigma_n = sqrt(n) r0 / N."""
    return np.sqrt(np.maximum(np.arange(n_radial), 1)) * radius / n_radial


def orthonormalizer(n_radial: int, radius: float) -> np.ndarray:
    """O with R_n = sum_m O_nm r^m exp(-r^2 / 2 sigma_m^2): Loewdin orthonormal over r^2 dr, applied to unit-norm primitives."""
    sig = gto_sigmas(n_radial, radius)
    n = np.arange(n_radial)
    a = 0.5 / sig[:, None] ** 2 + 0.5 / sig[None, :] ** 2
    p = 3 + n[:, None] + n[None, :]
    gram = np.array([[math.exp(math.lgamma(p[i, j] / 2) - (p[i, j] / 2) * math.log(a[i, j])) / 2 for j in range(n_radial)] for i in range(n_radial)])
    d = 1.0 / np.sqrt(np.diag(gram))
    w, v = np.linalg.eigh(gram * d[:, None] * d[None, :])
    return (v * w**-0.5) @ v.T * d[None, :]


class RadialBank(nn.Module):
    """R_n(r) values, Gauss-Legendre quadrature of r^2 R_n, and the table of I_n(k) = int r^2 R_n(r) j0(kr) dr up to k_max."""

    def __init__(self, cfg: RadialConfig, k_max: float, dtype: torch.dtype = torch.float64):
        super().__init__()
        self.cfg, self.k_max = cfg, float(k_max)
        sig = gto_sigmas(cfg.n_radial, cfg.radius)
        self.register_buffer("sigmas", torch.tensor(sig, dtype=dtype), persistent=False)
        self.register_buffer("ortho", torch.tensor(orthonormalizer(cfg.n_radial, cfg.radius), dtype=dtype), persistent=False)
        x, w = np.polynomial.legendre.leggauss(cfg.n_quad)
        r_max = 10.0 * float(sig.max())
        r = torch.tensor(0.5 * r_max * (x + 1.0), dtype=torch.float64)
        wr = (torch.tensor(0.5 * r_max * w, dtype=torch.float64) * r**2)[:, None] * self._radial64(r)
        self.register_buffer("quad_r", r.to(dtype), persistent=False)
        self.register_buffer("quad_wr", wr.to(dtype), persistent=False)  # (G,N)
        self.register_buffer("table", self._build_table(r, wr).to(dtype), persistent=False)

    def _radial64(self, r: Tensor) -> Tensor:
        sig, ortho = self.sigmas.double(), self.ortho.double()
        prim = r[..., None] ** torch.arange(self.cfg.n_radial, dtype=torch.float64) * torch.exp(-0.5 * (r[..., None] / sig) ** 2)
        return prim @ ortho.T

    def radial(self, r: Tensor) -> Tensor:
        """R_n(r), shape r.shape + (N,)."""
        prim = r[..., None] ** torch.arange(self.cfg.n_radial, dtype=r.dtype, device=r.device) * torch.exp(-0.5 * (r[..., None] / self.sigmas) ** 2)
        return prim @ self.ortho.T

    def _build_table(self, r: Tensor, wr: Tensor) -> Tensor:
        k = torch.linspace(0.0, self.k_max, self.cfg.table_size, dtype=torch.float64)
        rows = [torch.special.spherical_bessel_j0(kc[:, None] * r[None, :]) @ wr for kc in k.split(self.cfg.table_chunk)]
        return torch.cat(rows)

    def fourier(self, k: Tensor) -> Tensor:
        """I_n(|k|) by 4-point Lagrange interpolation on the uniform table, shape k.shape + (N,)."""
        h = self.k_max / (self.cfg.table_size - 1)
        x = k / h
        i = x.detach().floor().long().clamp(1, self.cfg.table_size - 3)
        t = (x - i).unsqueeze(-1)
        f = [self.table[i + o] for o in (-1, 0, 1, 2)]
        return (
            -t * (t - 1) * (t - 2) / 6 * f[0] + (t + 1) * (t - 1) * (t - 2) / 2 * f[1]
            - (t + 1) * t * (t - 2) / 2 * f[2] + (t + 1) * t * (t - 1) / 6 * f[3]
        )
