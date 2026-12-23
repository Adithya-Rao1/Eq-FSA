"""L3, L4 and autograd-force checks for the long-range kernels; measured errors are printed."""
from __future__ import annotations

import math

import torch

from baselines.longrange.kernels import EwaldConfig, ewald_energy, ewald_real_energy, ewald_reciprocal_energy

DT = torch.float64
MADELUNG = 1.7475645946


def _nacl(a=2.0):
    na = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
    cl = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]
    pos = torch.tensor(na + cl, dtype=DT) * (a / 2)
    q = torch.tensor([1.0] * 4 + [-1.0] * 4, dtype=DT)
    return pos, q, torch.zeros(8, dtype=torch.long), (torch.eye(3, dtype=DT) * a)[None]


def test_nacl_madelung_constant():
    pos, q, gi, cell = _nacl()
    e = ewald_energy(pos, q, gi, cell, EwaldConfig(alpha=1.6))[0].item()
    madelung = -e / 4.0
    print(f"NaCl Madelung {madelung:.12f} vs {MADELUNG}, error {abs(madelung - MADELUNG):.3e}")
    assert abs(madelung - MADELUNG) < 1e-8  # reference value is quoted to 1e-10; Ewald eps is 1e-10


def test_energy_independent_of_splitting_parameter():
    pos, q, gi, cell = _nacl()
    g = torch.Generator().manual_seed(1)
    pos2 = pos + 0.15 * torch.randn(pos.shape, generator=g, dtype=DT)
    for name, p in (("NaCl", pos), ("distorted NaCl", pos2)):
        es = [ewald_energy(p, q, gi, cell, EwaldConfig(alpha=a))[0].item() for a in (1.2, 1.6, 2.0, 2.6, 3.2)]
        spread = max(es) - min(es)
        print(f"{name}: energies {[f'{e:.10f}' for e in es]} spread {spread:.3e}")
        assert spread < 1e-8


def test_two_point_charges_reproduce_inverse_distance():
    L = 30.0
    cell = (torch.eye(3, dtype=DT) * L)[None]
    gi = torch.zeros(2, dtype=torch.long)
    q = torch.tensor([1.0, -1.0], dtype=DT)
    direction = torch.tensor([1.0, 2.0, 2.0], dtype=DT) / 3.0
    for r in (1.0, 2.0, 3.0):
        pos = torch.stack([torch.full((3,), 12.0, dtype=DT), torch.full((3,), 12.0, dtype=DT) + r * direction])
        e = ewald_energy(pos, q, gi, cell, EwaldConfig(alpha=0.35))[0].item()
        finite_box = -2.0 * math.pi * r**2 / (3.0 * L**3)  # dipole-image term under tin-foil boundaries
        print(f"r={r}: E={e:.9f}, -1/r={-1 / r:.9f}, dev {e + 1 / r:.3e}, predicted finite-box dev {finite_box:.3e}, residual {e + 1 / r - finite_box:.3e}")
        assert abs(e * r + 1) < 3e-3  # relative 1/r error is 2.1e-3 at r=3 from the finite-box term
        assert abs(e + 1 / r - finite_box) < 1e-2 * abs(finite_box)  # residual scales as r^4 / L^5: 0.08% of the term at r=1, 0.32% at r=2, 0.71% at r=3


def _random_neutral(seed=5, n=6):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n, generator=g, dtype=DT)
    return torch.rand(n, 3, generator=g, dtype=DT) * 5.0, q - q.mean(), torch.zeros(n, dtype=torch.long)


def test_reciprocal_energy_converges_monotonically_in_cutoff():
    pos, q, gi = _random_neutral()
    cell = torch.diag(torch.tensor([5.0, 5.5, 6.0], dtype=DT))[None]
    cuts = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
    es = [ewald_reciprocal_energy(pos, q, gi, cell, EwaldConfig(alpha=1.0, k_cutoff=k))[0].item() for k in cuts]
    ref = ewald_reciprocal_energy(pos, q, gi, cell, EwaldConfig(alpha=1.0, k_cutoff=14.0))[0].item()
    errs = [abs(ref - e) for e in es]
    print("k-cutoff energies", [f"{e:.8f}" for e in es], "errors", [f"{x:.2e}" for x in errs])
    assert all(b >= a for a, b in zip(es, es[1:]))
    assert all(b <= a for a, b in zip(errs, errs[1:]))
    assert errs[-1] < 1e-9


def test_triclinic_equals_rotated_orthorhombic():
    pos, q, gi = _random_neutral(seed=8)
    cell = torch.diag(torch.tensor([5.0, 5.5, 6.0], dtype=DT))
    shear = torch.tensor([[1, 1, 0], [0, 1, 2], [0, 0, 1]], dtype=DT)  # unimodular: same lattice, new basis
    tri = cell @ shear
    rot = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(2), dtype=DT))[0]
    if torch.linalg.det(rot) < 0:
        rot = -rot
    cfg = EwaldConfig(alpha=1.1)
    ref = [f(pos, q, gi, cell[None], cfg)[0].item() for f in (ewald_real_energy, ewald_reciprocal_energy)]
    got = [f(pos @ rot.T, q, gi, (rot @ tri)[None], cfg)[0].item() for f in (ewald_real_energy, ewald_reciprocal_energy)]
    print(f"real {ref[0]:.10f} vs {got[0]:.10f}; reciprocal {ref[1]:.10f} vs {got[1]:.10f}; errors {abs(ref[0] - got[0]):.3e}, {abs(ref[1] - got[1]):.3e}")
    assert abs(ref[0] - got[0]) < 1e-8 and abs(ref[1] - got[1]) < 1e-8


def test_autograd_forces_match_finite_differences():
    pos = torch.tensor([[0.3, 0.2, 0.1], [1.9, 1.1, 0.7], [0.8, 2.1, 1.6]], dtype=DT, requires_grad=True)
    q = torch.tensor([1.0, -0.6, 0.2], dtype=DT)
    gi = torch.zeros(3, dtype=torch.long)
    cell = torch.tensor([[3.0, 0.0, 0.0], [0.7, 3.2, 0.0], [0.4, -0.5, 3.4]], dtype=DT).T[None]
    cfg = EwaldConfig(alpha=1.0)
    force = -torch.autograd.grad(ewald_energy(pos, q, gi, cell, cfg).sum(), pos)[0]
    h, fd = 1e-5, torch.zeros(3, 3, dtype=DT)
    for i in range(3):
        for c in range(3):
            d = torch.zeros(3, 3, dtype=DT)
            d[i, c] = h
            ep, em = (ewald_energy(pos.detach() + s * d, q, gi, cell, cfg).sum() for s in (1, -1))
            fd[i, c] = -(ep - em) / (2 * h)
    err = (force - fd).abs().max().item()
    print(f"force vs finite difference max error {err:.3e}, max |F| {force.abs().max().item():.3f}")
    assert torch.isfinite(force).all() and err < 1e-7


def test_autograd_strain_derivative_matches_finite_differences():
    pos, q, gi, cell = _nacl()
    g = torch.Generator().manual_seed(2)
    pos = pos + 0.1 * torch.randn(pos.shape, generator=g, dtype=DT)
    cfg = EwaldConfig(alpha=1.6)

    def energy(eps):
        f = torch.eye(3, dtype=DT) + 0.5 * (eps + eps.T)
        return ewald_energy(pos @ f, q, gi, cell @ f, cfg)[0]

    eps0 = 0.02 * torch.randn(3, 3, generator=g, dtype=DT).requires_grad_(True)
    (grad,) = torch.autograd.grad(energy(eps0), eps0)
    h, fd = 1e-6, torch.zeros(3, 3, dtype=DT)
    for i in range(3):
        for j in range(3):
            d = torch.zeros(3, 3, dtype=DT)
            d[i, j] = h
            fd[i, j] = (energy(eps0.detach() + d) - energy(eps0.detach() - d)) / (2 * h)
    err = (grad - fd).abs().max().item()
    print(f"strain derivative max |autograd - fd| {err:.3e}, max |fd| {fd.abs().max().item():.3e}")
    assert err < 1e-6 * fd.abs().max().item()
