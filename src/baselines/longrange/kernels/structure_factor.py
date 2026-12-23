"""Structure factor S(k) = sum_i q_i exp(i k.r_i) per graph, returned as real and imaginary parts."""
from __future__ import annotations

import torch


def structure_factor(
    positions: torch.Tensor, charges: torch.Tensor, graph_index: torch.Tensor, kvecs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """positions (N,3), charges (N,), graph_index (N,), kvecs (B,M,3) -> (re, im), each (B,M)."""
    phase = torch.einsum("nmc,nc->nm", kvecs[graph_index], positions)
    out = positions.new_zeros(kvecs.shape[:2] + (2,))
    out.index_add_(0, graph_index, torch.stack((torch.cos(phase), torch.sin(phase)), -1) * charges[:, None, None])
    return out[..., 0], out[..., 1]
