"""LODE l=0 coefficients c_{i,a,n} = int d3r R_n(r) Y_00 V_a(r_i + r) of the species-resolved Gaussian-smeared Coulomb potential field."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from baselines.longrange.kernels import kvector_grid
from baselines.longrange.standalone.lode_basis import RadialBank, RadialConfig
from baselines.longrange.standalone.lode_graph import graph_pairs, pad_slots

SQRT_4PI = math.sqrt(4.0 * math.pi)


@dataclass(frozen=True)
class LongRangeConfig:
    smearing: float = 1.0
    k_cutoff: float | None = None  # default 2 pi / smearing, where exp(-sigma^2 k^2 / 2) = 3e-9
    mode_chunk: int = 4096
    pair_chunk: int = 20000

    def resolved_k_cutoff(self) -> float:
        return self.k_cutoff if self.k_cutoff is not None else 2.0 * math.pi / self.smearing


def periodic_coefficients(
    bank: RadialBank, cfg: LongRangeConfig, positions: Tensor, species: Tensor, graph_index: Tensor, cell: Tensor, num_species: int
) -> Tensor:
    """(N,S,n) for fully periodic graphs: c = 2 sqrt(4 pi) / V sum_{k in half space} 4 pi exp(-s^2 k^2 / 2) / k^2 Re[S_a(k)* e^{i k r_i}] I_n(|k|)."""
    nb = cell.shape[0]
    slot, n_max = pad_slots(graph_index, nb)
    pad_pos = positions.new_zeros(nb, n_max, 3).index_put((graph_index, slot), positions)
    onehot = positions.new_zeros(nb, n_max, num_species).index_put((graph_index, slot), torch.nn.functional.one_hot(species, num_species).to(positions.dtype))
    grid = kvector_grid(cell, cfg.resolved_k_cutoff(), half_space=True)
    total = positions.new_zeros(nb, n_max, num_species, bank.cfg.n_radial)
    for a in range(0, grid.kvecs.shape[1], cfg.mode_chunk):
        kv, mk = grid.kvecs[:, a : a + cfg.mode_chunk], grid.mask[:, a : a + cfg.mode_chunk]
        k2 = (kv * kv).sum(-1).clamp(min=1e-30)
        weight = 8.0 * math.pi * torch.exp(-0.5 * cfg.smearing**2 * k2) / k2 * mk
        phase = torch.einsum("bnc,bmc->bnm", pad_pos, kv)
        cos, sin = torch.cos(phase), torch.sin(phase)
        s_cos, s_sin = torch.einsum("bns,bnm->bsm", onehot, cos), torch.einsum("bns,bnm->bsm", onehot, sin)
        field = torch.einsum("bsm,bnm->bnsm", s_cos, cos) + torch.einsum("bsm,bnm->bnsm", s_sin, sin)
        total = total + torch.einsum("bnsm,bmk->bnsk", field, weight[..., None] * bank.fourier(k2.sqrt()))
    volume = torch.linalg.det(cell).abs()
    return (SQRT_4PI / volume[:, None, None, None] * total)[graph_index, slot]


def _antiderivative(s: Tensor, a: float) -> Tensor:
    return s * torch.erf(s / a) + a / math.sqrt(math.pi) * torch.exp(-((s / a) ** 2))


def isolated_coefficients(
    bank: RadialBank, cfg: LongRangeConfig, positions: Tensor, species: Tensor, graph_index: Tensor, num_species: int
) -> Tensor:
    """(N,S,n) without periodic images: shell average of erf(d/a)/d over radius r around r_i is [F(r+d) - F(r-d)] / (2 r d), a = sqrt(2) sigma, F(s) = s erf(s/a) + a e^{-s^2/a^2} / sqrt(pi)."""
    n_atoms, n_rad = positions.shape[0], bank.cfg.n_radial
    a = math.sqrt(2.0) * cfg.smearing
    r = bank.quad_r
    own = SQRT_4PI * (torch.erf(r / a) / r) @ bank.quad_wr  # j = i: shell average of the own smeared charge
    out = positions.new_zeros(n_atoms * num_species, n_rad).index_add(0, torch.arange(n_atoms, device=positions.device) * num_species + species, own.expand(n_atoms, n_rad))
    i, j = graph_pairs(graph_index)
    for lo in range(0, len(i), cfg.pair_chunk):
        ic, jc = i[lo : lo + cfg.pair_chunk], j[lo : lo + cfg.pair_chunk]
        d = (positions[jc] - positions[ic]).norm(dim=-1)[:, None]
        avg = (_antiderivative(r + d, a) - _antiderivative(r - d, a)) / (2.0 * r * d)
        out = out.index_add(0, ic * num_species + species[jc], SQRT_4PI * avg @ bank.quad_wr)
    return out.view(n_atoms, num_species, n_rad)


def featomic_coefficients(
    cfg: LongRangeConfig, radial: RadialConfig, positions: Tensor, atomic_numbers: Tensor, graph_index: Tensor, cell: Tensor, species_z: list[int]
) -> Tensor:
    """(N,S,n) for fully periodic graphs from featomic's LodeSphericalExpansion (same basis, same normalization)."""
    import featomic.torch as ft
    from metatomic.torch import System

    calc = ft.LodeSphericalExpansion(
        density={"type": "SmearedPowerLaw", "smearing": cfg.smearing, "exponent": 1},
        basis={"type": "TensorProduct", "max_angular": 0, "radial": {"type": "Gto", "max_radial": radial.n_radial - 1, "radius": radial.radius}, "spline_accuracy": 1e-10},
        k_cutoff=cfg.resolved_k_cutoff(),
    )
    counts = torch.bincount(graph_index, minlength=cell.shape[0])
    order = torch.argsort(graph_index, stable=True)  # atoms of graph g in input order, the order featomic reports them in
    starts = torch.cumsum(counts, 0) - counts
    pbc = torch.ones(3, dtype=torch.bool)
    systems = [
        System(types=atomic_numbers[m].to(torch.int32), positions=positions[m], cell=cell[g].T.contiguous(), pbc=pbc)
        for g, m in enumerate(order.split(counts.tolist()))
    ]
    out = positions.new_zeros(positions.shape[0], len(species_z), radial.n_radial)
    z_index = {z: s for s, z in enumerate(species_z)}
    for key, block in calc.compute(systems).items():
        neighbor = z_index.get(int(key["neighbor_type"]))
        if neighbor is None:
            continue
        sample = block.samples.values.long()
        rows = order[starts[sample[:, 0]] + sample[:, 1]]
        out = out.index_put((rows, torch.full_like(rows, neighbor)), block.values[:, 0, :].to(out.dtype))
    return out
