"""Ewald splitting parameters; give alpha or r_cut and the rest follows from the target accuracy eps."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional


@dataclass(frozen=True)
class EwaldConfig:
    alpha: Optional[float] = None
    r_cut: Optional[float] = None
    k_cutoff: Optional[float] = None
    eps: float = 1e-10
    coulomb_constant: float = 1.0
    half_space: bool = True


def resolve_ewald(cfg: EwaldConfig) -> EwaldConfig:
    if cfg.alpha is None and cfg.r_cut is None:
        raise ValueError("EwaldConfig needs alpha or r_cut")
    s = math.sqrt(-math.log(cfg.eps))
    alpha = cfg.alpha if cfg.alpha is not None else s / cfg.r_cut
    r_cut = cfg.r_cut if cfg.r_cut is not None else s / alpha
    k_cutoff = cfg.k_cutoff if cfg.k_cutoff is not None else 2.0 * alpha * s
    return replace(cfg, alpha=alpha, r_cut=r_cut, k_cutoff=k_cutoff)
