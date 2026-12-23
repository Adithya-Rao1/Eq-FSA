"""L11 and electrostatics cross-checks for the 4G-HDNNP: vectorized symmetry functions, Coulomb matrices and QEq against naive loops and the Ewald kernels."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import torch

from baselines.contract.batch import collate
from baselines.longrange.kernels import EwaldConfig, ewald_energy
from baselines.longrange.standalone.hdnnp4g_descriptors import SymmetryConfig, num_features, symmetry_functions
from baselines.longrange.standalone.hdnnp4g_geometry import neighbor_tensors, pad_layout, to_padded
from baselines.longrange.standalone.hdnnp4g_qeq import COULOMB_EV_ANGSTROM as KE
from baselines.longrange.standalone.hdnnp4g_qeq import ewald_gaussian_matrix, gaussian_pair_matrix, solve_qeq
from baselines.tests.hdnnp4g_fixtures import CELL, DT


def _fc(r, rc):
    return 0.5 * (math.cos(math.pi * r / rc) + 1.0) if r < rc else 0.0


def _naive_sf(pos, z_idx, cell, pbc, cfg, n_species):
    """Behler G2 and G3/G4 by explicit loops over atoms, images and neighbor pairs."""
    n = len(pos)
    rng = [range(-2, 3) if p else range(1) for p in pbc]
    out = np.zeros((n, num_features(cfg, n_species)))
    pairs = [(a, b) for a in range(n_species) for b in range(a, n_species)]
    n_rad, n_ang = len(cfg.radial_eta), len(cfg.angular_eta)
    for i in range(n):
        nb = []
        for j in range(n):
            for sh in itertools.product(*rng):
                if j == i and sh == (0, 0, 0):
                    continue
                v = pos[j] + cell @ np.array(sh) - pos[i]
                if np.linalg.norm(v) < cfg.r_cut:
                    nb.append((z_idx[j], v))
        for s, v in nb:
            r = np.linalg.norm(v)
            for p in range(n_rad):
                out[i, s * n_rad + p] += math.exp(-cfg.radial_eta[p] * (r - cfg.radial_rs[p]) ** 2) * _fc(r, cfg.r_cut)
        base = n_species * n_rad
        for a, (sj, vj) in enumerate(nb):
            for b, (sk, vk) in enumerate(nb):
                if b <= a:
                    continue
                rj, rk, rjk = np.linalg.norm(vj), np.linalg.norm(vk), np.linalg.norm(vj - vk)
                cos = vj @ vk / (rj * rk)
                pair = pairs.index((min(sj, sk), max(sj, sk)))
                for p in range(n_ang):
                    eta, zeta, lam = cfg.angular_eta[p], cfg.angular_zeta[p], cfg.angular_lambda[p]
                    sq = rj**2 + rk**2 + (rjk**2 if cfg.narrow else 0.0)
                    fc = _fc(rj, cfg.r_cut) * _fc(rk, cfg.r_cut) * (_fc(rjk, cfg.r_cut) if cfg.narrow else 1.0)
                    out[i, base + pair * n_ang + p] += 2 ** (1 - zeta) * max(1 + lam * cos, 0.0) ** zeta * math.exp(-eta * sq) * fc
    return out


@pytest.mark.parametrize("narrow", [True, False])
@pytest.mark.parametrize("periodic", [False, True])
def test_L11_symmetry_functions_equal_naive_loops(periodic, narrow):
    g = np.random.default_rng(5)
    cell = CELL if periodic else np.zeros((3, 3))
    pos = g.uniform(0, 4.5, (6, 3))
    z_idx = np.array([0, 1, 2, 1, 0, 2])
    cfg = SymmetryConfig(r_cut=4.0, narrow=narrow)
    b = collate([{"positions": pos, "atomic_numbers": [1, 6, 8, 6, 1, 8], "cell": cell.T, "pbc": [periodic] * 3}], DT)
    lay = pad_layout(b.graph_index, 1)
    nbr = neighbor_tensors(to_padded(b.positions, b.graph_index, lay, 1), lay.mask, b.cell, b.pbc, cfg.r_cut)
    vec = symmetry_functions(nbr, torch.as_tensor(z_idx)[None], cfg, 3)[0].numpy()
    ref = _naive_sf(pos, z_idx, cell.T, [periodic] * 3, cfg, 3)
    err = np.abs(vec - ref).max()
    print(f"periodic={periodic} narrow={narrow}: {vec.shape[1]} features, max |vectorized - naive| = {err:.2e}, max value {np.abs(ref).max():.2f}")
    assert err < 1e-12


def test_naive_qeq_from_eq6_and_eq7_matches_the_batched_solve():
    g = np.random.default_rng(1)
    n = 5
    pos, sigma = g.uniform(0, 4, (n, 3)), g.uniform(0.3, 1.5, n)
    chi, j = g.normal(size=n), g.uniform(4, 9, n)
    big = np.zeros((n + 1, n + 1))
    for a in range(n):
        for c in range(n):
            if a == c:
                big[a, a] = j[a] + KE / (sigma[a] * math.sqrt(math.pi))
            else:
                r = np.linalg.norm(pos[a] - pos[c])
                big[a, c] = KE * math.erf(r / math.sqrt(2 * (sigma[a] ** 2 + sigma[c] ** 2))) / r
    big[:n, n], big[n, :n] = 1.0, 1.0
    ref = np.linalg.solve(big, np.concatenate([-chi, [1.0]]))[:n]
    t = lambda x: torch.as_tensor(x, dtype=DT)[None]  # noqa: E731
    mask = torch.ones(1, n, dtype=torch.bool)
    q = solve_qeq(gaussian_pair_matrix(t(pos), mask, t(sigma)), t(j), t(chi), mask, torch.tensor([1.0], dtype=DT))[0].numpy()
    print(f"max |batched - naive| charge = {np.abs(q - ref).max():.2e}")
    assert np.abs(q - ref).max() < 1e-12


def test_qeq_solution_is_stationary_and_a_minimum_on_the_constraint_surface():
    g = np.random.default_rng(2)
    pos, sigma = torch.tensor(g.uniform(0, 4, (1, 6, 3)), dtype=DT), torch.tensor(g.uniform(0.3, 1.5, (1, 6)), dtype=DT)
    chi, j = torch.tensor(g.normal(size=(1, 6)), dtype=DT), torch.tensor(g.uniform(4, 9, (1, 6)), dtype=DT)
    mask = torch.ones(1, 6, dtype=torch.bool)
    m = gaussian_pair_matrix(pos, mask, sigma)
    q = solve_qeq(m, j, chi, mask, torch.tensor([-1.0], dtype=DT))
    grad = torch.einsum("bij,bj->bi", m, q) + j * q + chi
    energy = lambda x: (chi * x + 0.5 * j * x**2).sum() + 0.5 * (x @ m[0] @ x.T)  # noqa: E731
    d = torch.randn(1, 6, dtype=DT, generator=torch.Generator().manual_seed(0))
    d = d - d.mean()
    print(f"spread of dE/dq over atoms {float(grad.max() - grad.min()):.2e}; E(q+d) - E(q) = {float(energy(q + 0.1 * d) - energy(q)):.3e}")
    assert grad.max() - grad.min() < 1e-12 and energy(q + 0.1 * d) > energy(q)


def _naive_ewald_matrix(pos, sigma, cell, alpha, r_cut, k_cut):
    n = len(pos)
    m = np.zeros((n, n))
    nmax = [int(math.ceil(r_cut / h)) + 1 for h in 1.0 / np.linalg.norm(np.linalg.inv(cell), axis=1)]
    vol = abs(np.linalg.det(cell))
    recip = 2 * math.pi * np.linalg.inv(cell).T
    kn = int(k_cut * max(np.linalg.norm(cell, axis=0)) / (2 * math.pi)) + 1
    for i in range(n):
        for j in range(n):
            gamma2 = None if sigma is None else sigma[i] ** 2 + sigma[j] ** 2
            for sh in itertools.product(*[range(-k, k + 1) for k in nmax]):
                if i == j and sh == (0, 0, 0):
                    continue
                r = np.linalg.norm(pos[j] - pos[i] + cell @ np.array(sh))
                if r < r_cut:
                    m[i, j] += (math.erfc(alpha * r) - (0.0 if sigma is None else math.erfc(r / math.sqrt(2 * gamma2)))) / r
            for nv in itertools.product(range(-kn, kn + 1), repeat=3):
                kv = recip @ np.array(nv)
                k2 = kv @ kv
                if 0 < k2 <= k_cut**2:
                    m[i, j] += 4 * math.pi / vol * math.exp(-k2 / (4 * alpha**2)) / k2 * math.cos(kv @ (pos[i] - pos[j]))
            m[i, j] += -math.pi / (alpha**2 * vol)
        m[i, i] += -2 * alpha / math.sqrt(math.pi) + (0.0 if sigma is None else 1.0 / (sigma[i] * math.sqrt(math.pi)))
    return KE * m


def _periodic_setup(seed=0):
    g = np.random.default_rng(seed)
    pos, sigma = g.uniform(0, 4, (3, 3)), np.array([0.31, 0.76, 0.66])
    cfg = EwaldConfig(alpha=0.8, r_cut=7.0, eps=1e-10, coulomb_constant=KE)
    t = lambda x: torch.as_tensor(x, dtype=DT)[None]  # noqa: E731
    return pos, sigma, cfg, t


def test_L11_ewald_gaussian_matrix_equals_naive_loops():
    pos, sigma, cfg, t = _periodic_setup()
    kcut = 2 * 0.8 * math.sqrt(-math.log(1e-10))
    mask = torch.ones(1, 3, dtype=torch.bool)
    for s in (None, sigma):
        vec = ewald_gaussian_matrix(t(pos), mask, None if s is None else t(s), torch.as_tensor(CELL.T, dtype=DT)[None], cfg, KE)[0].numpy()
        ref = _naive_ewald_matrix(pos, s, CELL.T, 0.8, 7.0, kcut)
        err = np.abs(vec - ref).max()
        print(f"{'point' if s is None else 'gaussian'}: max |vectorized - naive| = {err:.2e} eV/e^2, max entry {np.abs(ref).max():.2f}")
        assert err < 1e-9  # same truncation sets; difference is summation order over ~1e3 terms of size 1e1


def test_point_charge_matrix_reproduces_the_ewald_kernel_energy():
    pos, _, cfg, t = _periodic_setup(1)
    q = torch.tensor([[0.7, -0.4, 0.9]], dtype=DT)
    cell = torch.as_tensor(CELL.T, dtype=DT)[None]
    m = ewald_gaussian_matrix(t(pos), torch.ones(1, 3, dtype=torch.bool), None, cell, cfg, 1.0)
    e = 0.5 * q @ m[0] @ q.T
    ref = ewald_energy(t(pos)[0], q[0], torch.zeros(3, dtype=torch.long), cell, EwaldConfig(alpha=0.8, r_cut=7.0, eps=1e-10))
    print(f"matrix {float(e):.12f} kernel {float(ref):.12f} diff {abs(float(e - ref)):.2e} (net charge {float(q.sum()):.1f})")
    assert abs(float(e - ref)) < 1e-10


def test_gaussian_ewald_energy_is_independent_of_the_splitting_parameter():
    pos, sigma, _, t = _periodic_setup(2)
    q = torch.tensor([[0.5, -1.2, 0.9]], dtype=DT)
    cell, mask = torch.as_tensor(CELL.T, dtype=DT)[None], torch.ones(1, 3, dtype=torch.bool)
    e = []
    for alpha in (0.55, 0.8):
        m = ewald_gaussian_matrix(t(pos), mask, t(sigma), cell, EwaldConfig(alpha=alpha, r_cut=12.0, eps=1e-12, coulomb_constant=KE), KE)
        e.append(float(0.5 * q @ m[0] @ q.T))
    print(f"alpha 0.55: {e[0]:.10f}  alpha 0.80: {e[1]:.10f}  diff {abs(e[0] - e[1]):.2e} (net charge {float(q.sum()):.1f})")
    assert abs(e[0] - e[1]) < 1e-8


def test_narrow_gaussians_reduce_to_the_point_charge_kernel_energy():
    pos, _, cfg, t = _periodic_setup(3)
    sigma = np.full(3, 0.01)
    q = torch.tensor([[0.5, -0.3, -0.2]], dtype=DT)
    cell, mask = torch.as_tensor(CELL.T, dtype=DT)[None], torch.ones(1, 3, dtype=torch.bool)
    m = ewald_gaussian_matrix(t(pos), mask, t(sigma), cell, cfg, 1.0)
    e = float(0.5 * q @ m[0] @ q.T) - float((q**2).sum()) / (2 * 0.01 * math.sqrt(math.pi))
    ref = float(ewald_energy(t(pos)[0], q[0], torch.zeros(3, dtype=torch.long), cell, EwaldConfig(alpha=0.8, r_cut=7.0, eps=1e-10)))
    print(f"gaussian (sigma 0.01) minus self {e:.10f}, point {ref:.10f}, diff {abs(e - ref):.2e}")
    assert abs(e - ref) < 1e-8
