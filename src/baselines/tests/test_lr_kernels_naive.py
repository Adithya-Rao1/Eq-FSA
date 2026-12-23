"""L11: each vectorized long-range kernel equals a naive loop reference; measured errors are printed."""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch

from baselines.longrange.kernels import (
    EwaldConfig, ewald_energy, ewald_net_charge_energy, ewald_real_energy, ewald_reciprocal_energy,
    ewald_self_energy, kvector_grid, structure_factor,
)

DT = torch.float64


def make_batch():
    g = torch.Generator().manual_seed(3)
    cells = torch.tensor([[[4.0, 0, 0], [0, 5.0, 0], [0, 0, 6.0]],
                          [[4.5, 0.0, 0.0], [1.2, 4.0, 0.0], [-0.8, 0.9, 5.0]]], dtype=DT).transpose(-1, -2)
    counts = [3, 4]
    gi = torch.repeat_interleave(torch.arange(2), torch.tensor(counts))
    pos = torch.rand(sum(counts), 3, generator=g, dtype=DT) * 6.0 - 1.0
    q = torch.tensor([1.0, -0.5, 0.3, -1.0, 0.7, 0.2, -0.4], dtype=DT)
    return pos, q, gi, cells


def naive_kset(cell, kcut, half):
    recip = 2 * math.pi * np.linalg.inv(cell).T
    n_max = [int(kcut * np.linalg.norm(cell[:, i]) / (2 * math.pi)) for i in range(3)]
    out = []
    for n in itertools.product(*[range(-m, m + 1) for m in n_max]):
        k = recip @ np.array(n, dtype=float)
        if not 0 < k @ k <= kcut**2:
            continue
        if half and not (n > (0, 0, 0)):
            continue
        out.append(k)
    return np.array(out)


def naive_real(pos, q, cell, cfg, span=4):
    e = 0.0
    for i, j in itertools.product(range(len(pos)), repeat=2):
        for n in itertools.product(range(-span, span + 1), repeat=3):
            if i == j and n == (0, 0, 0):
                continue
            r = np.linalg.norm(pos[j] - pos[i] + cell @ np.array(n, dtype=float))
            if r < cfg.r_cut:
                e += 0.5 * cfg.coulomb_constant * q[i] * q[j] * math.erfc(cfg.alpha * r) / r
    return e


def naive_recip(pos, q, cell, cfg):
    e = 0.0
    for k in naive_kset(cell, cfg.k_cutoff, False):
        s = sum(qi * np.exp(1j * k @ ri) for qi, ri in zip(q, pos))
        e += math.exp(-k @ k / (4 * cfg.alpha**2)) / (k @ k) * abs(s) ** 2
    return cfg.coulomb_constant * 2 * math.pi / abs(np.linalg.det(cell)) * e


CFG = EwaldConfig(alpha=0.9, r_cut=3.2, k_cutoff=4.5, coulomb_constant=2.5)


def test_kvector_grid_matches_naive_set():
    _, _, _, cells = make_batch()
    for half in (True, False):
        grid = kvector_grid(cells, 4.5, half)
        worst = 0.0
        for b in range(2):
            ref = naive_kset(cells[b].numpy(), 4.5, half)
            got = grid.kvecs[b][grid.mask[b]].numpy()
            assert len(ref) == len(got)
            dist = np.linalg.norm(ref[:, None] - got[None], axis=-1)
            worst = max(worst, dist.min(1).max(), dist.min(0).max())
        print(f"kvector_grid half={half} max set mismatch {worst:.3e}")
        assert worst < 1e-12  # measured 0


def test_structure_factor_matches_naive():
    pos, q, gi, cells = make_batch()
    grid = kvector_grid(cells, 4.5)
    re, im = structure_factor(pos, q, gi, grid.kvecs)
    worst = 0.0
    for b in range(2):
        for m in range(grid.kvecs.shape[1]):
            s = sum(q[i].item() * np.exp(1j * (grid.kvecs[b, m] @ pos[i]).item()) for i in range(len(q)) if gi[i] == b)
            worst = max(worst, abs(s - complex(re[b, m].item(), im[b, m].item())))
    print(f"structure_factor max error {worst:.3e}")
    assert worst < 1e-12  # measured 4.9e-15


def test_real_and_reciprocal_match_naive():
    pos, q, gi, cells = make_batch()
    real = ewald_real_energy(pos, q, gi, cells, CFG)
    rec = ewald_reciprocal_energy(pos, q, gi, cells, CFG)
    for b in range(2):
        sel = gi == b
        args = (pos[sel].numpy(), q[sel].numpy(), cells[b].numpy(), CFG)
        er, ek = abs(real[b].item() - naive_real(*args)), abs(rec[b].item() - naive_recip(*args))
        print(f"graph {b}: |E_real|={abs(real[b].item()):.3e} |E_rec|={abs(rec[b].item()):.3e} real error {er:.3e}, reciprocal error {ek:.3e}")
        assert er < 1e-11 and ek < 1e-11  # measured at most 3e-17 and 2e-16


def test_self_and_background_match_naive():
    pos, q, gi, cells = make_batch()
    self_e, bg = ewald_self_energy(q, gi, 2, CFG), ewald_net_charge_energy(q, gi, cells, CFG)
    worst = 0.0
    for b in range(2):
        qb = q[gi == b]
        ref_self = -CFG.coulomb_constant * CFG.alpha / math.sqrt(math.pi) * sum(x.item() ** 2 for x in qb)
        ref_bg = -CFG.coulomb_constant * math.pi * qb.sum().item() ** 2 / (2 * CFG.alpha**2 * abs(np.linalg.det(cells[b].numpy())))
        worst = max(worst, abs(self_e[b].item() - ref_self), abs(bg[b].item() - ref_bg))
    print(f"self and background max error {worst:.3e}")
    assert worst < 1e-13  # measured 3.5e-18


def test_total_is_sum_of_parts():
    pos, q, gi, cells = make_batch()
    parts = (ewald_real_energy(pos, q, gi, cells, CFG) + ewald_reciprocal_energy(pos, q, gi, cells, CFG)
             + ewald_self_energy(q, gi, 2, CFG) + ewald_net_charge_energy(q, gi, cells, CFG))
    assert torch.equal(parts, ewald_energy(pos, q, gi, cells, CFG))
