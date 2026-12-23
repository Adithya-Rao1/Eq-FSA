"""Real spherical harmonics of unit vectors up to l_max, built from polynomials in x, y, z (no poles)."""
from __future__ import annotations

import math

import torch
from torch import Tensor


def sh_index(l: int, m: int) -> int:
    return l * l + l + m


def real_spherical_harmonics(unit: Tensor, l_max: int) -> Tensor:
    """(P,3) unit vectors to (P,(l_max+1)^2), l-major with m = -l..l; Y_lm = sqrt(2) N_lm Q_l^m(z) cos or sin of m phi."""
    x, y, z = unit.unbind(-1)
    cos_m, sin_m = [torch.ones_like(x)], [torch.zeros_like(x)]
    for _ in range(l_max):
        c, s = cos_m[-1], sin_m[-1]
        cos_m.append(c * x - s * y)
        sin_m.append(s * x + c * y)
    out = [None] * (l_max + 1) ** 2
    for m in range(l_max + 1):
        q_prev, q = None, torch.full_like(x, float(math.prod(range(1, 2 * m, 2))))  # Q_m^m = (2m-1)!!
        for l in range(m, l_max + 1):
            if l > m:
                q_next = ((2 * l - 1) * z * q - ((l + m - 1) * q_prev if q_prev is not None else 0.0)) / (l - m)
                q_prev, q = q, q_next
            norm = math.sqrt((2 * l + 1) / (4 * math.pi) * math.factorial(l - m) / math.factorial(l + m))
            if m == 0:
                out[sh_index(l, 0)] = norm * q
            else:
                out[sh_index(l, m)] = math.sqrt(2.0) * norm * q * cos_m[m]
                out[sh_index(l, -m)] = math.sqrt(2.0) * norm * q * sin_m[m]
    return torch.stack(out, dim=-1)
