"""L1, L2, L5, L11 for the Ewald message passing add-on on tiny synthetic batches."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from baselines.longrange.addons.ewald_mp import EwaldMP, EwaldMPConfig  # noqa: E402
from baselines.longrange.kernels.kvectors import reciprocal_lattice  # noqa: E402

F = 5
CFG = EwaldMPConfig(k_cutoff=1.2, n_rbf=6, n_shells=12)
CELLS = torch.tensor([[[5.0, 0.8, 0.3], [0.0, 4.6, 0.5], [0.0, 0.0, 5.4]], [[4.2, 0.0, 0.0], [1.0, 4.9, 0.0], [0.4, 0.7, 5.1]]], dtype=torch.float64)


def _module(seed=0):
    torch.manual_seed(seed)
    return EwaldMP(F, CFG).double()


def _batch(seed=1, periodic=(True, True, False, False), n_each=(3, 4, 3, 4)):
    g = torch.Generator().manual_seed(seed)
    n_graphs = len(n_each)
    graph_index = torch.repeat_interleave(torch.arange(n_graphs), torch.tensor(n_each))
    cell = torch.zeros(n_graphs, 3, 3, dtype=torch.float64)
    cell[:2] = CELLS
    pbc = torch.tensor([[p] * 3 for p in periodic])
    pos = torch.randn(len(graph_index), 3, generator=g, dtype=torch.float64) * 1.5
    h = torch.randn(len(graph_index), F, generator=g, dtype=torch.float64)
    return h, pos, graph_index, cell, pbc, torch.zeros(n_graphs, dtype=torch.float64)


def _random_rotation(seed=3):
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(seed), dtype=torch.float64))
    return q * torch.sign(torch.diagonal(r))


def _naive(module, h, pos, graph_index, cell, pbc):
    hres = (h + module.pre(h)).detach().numpy()
    x, g = pos.detach().numpy(), graph_index.numpy()
    out = np.zeros_like(hres)
    k_cut = module.cfg.k_cutoff
    for i in range(len(x)):
        b = int(g[i])
        if bool(pbc[b].all()):
            lat = cell[b].numpy()
            recip = reciprocal_lattice(cell[b]).numpy()
            n_max = [int(k_cut * np.linalg.norm(lat[:, c]) / (2 * math.pi)) for c in range(3)]
            for n in itertools.product(*[range(-m, m + 1) for m in n_max]):
                k = recip @ np.array(n, dtype=float)
                kk = np.linalg.norm(k)
                if kk == 0 or kk > k_cut:
                    continue
                s = sum(hres[j] * np.exp(-1j * k @ x[j]) for j in range(len(x)) if g[j] == b)
                phi = module.rbf_filter(torch.tensor(kk, dtype=torch.float64)).detach().numpy()
                out[i] += (np.exp(1j * k @ x[i]) * s).real * phi / abs(np.linalg.det(lat))
        else:
            for j in range(len(x)):
                if g[j] != b:
                    continue
                r = np.linalg.norm(x[i] - x[j])
                for kq, wq in zip(module.shell_k.numpy(), module.shell_weight.numpy()):
                    sinc = 1.0 if i == j else math.sin(kq * r) / (kq * r)
                    phi = module.rbf_filter(torch.tensor(kq, dtype=torch.float64)).detach().numpy()
                    out[i] += hres[j] * wq * phi * sinc
    return module.post(torch.tensor(out)).detach()


def test_vectorized_equals_naive_loops_mixed_batch():
    m = _module()
    h, pos, g, cell, pbc, q = _batch()
    err = (m(h, pos, g, cell, pbc, q) - _naive(m, h, pos, g, cell, pbc)).abs().max().item()
    print(f"L11 max abs error vs naive loops: {err:.3e}")
    assert err < 1e-12


def test_debye_kernel_equals_direct_orientation_average():
    nodes, weights = np.polynomial.legendre.leggauss(40)
    phi = np.arange(80) * 2 * math.pi / 80
    u = np.array([[math.sqrt(1 - c * c) * math.cos(p), math.sqrt(1 - c * c) * math.sin(p), c] for c in nodes for p in phi])
    w = np.repeat(weights, len(phi)) / (2 * len(phi))
    for k, r in [(0.7, 1.3), (1.4, 6.0), (0.2, 0.0)]:
        avg = float((w * np.cos(k * r * u[:, 2])).sum())
        ref = 1.0 if r == 0 else math.sin(k * r) / (k * r)
        assert abs(avg - ref) < 1e-12


def test_gate_off_gives_exact_zeros():
    m = _module()
    m.enabled = False
    h, pos, g, cell, pbc, q = _batch()
    assert torch.count_nonzero(m(h, pos, g, cell, pbc, q)) == 0


def test_gate_on_output_is_nonzero_for_both_branches():
    m = _module()
    h, pos, g, cell, pbc, q = _batch()
    out = m(h, pos, g, cell, pbc, q)
    assert out[g < 2].abs().max() > 1e-6 and out[g >= 2].abs().max() > 1e-6


def test_rotation_translation_permutation_invariance():
    m = _module()
    h, pos, g, cell, pbc, q = _batch()
    base = m(h, pos, g, cell, pbc, q)
    rot = _random_rotation()
    errs = {
        "rotation": (m(h, pos @ rot.T, g, torch.einsum("ij,bjc->bic", rot, cell), pbc, q) - base).abs().max(),
        "translation": (m(h, pos + torch.tensor([0.37, -1.2, 2.5], dtype=torch.float64), g, cell, pbc, q) - base).abs().max(),
    }
    perm = torch.randperm(len(g), generator=torch.Generator().manual_seed(7))
    errs["permutation"] = (m(h[perm], pos[perm], g[perm], cell, pbc, q) - base[perm]).abs().max()
    print({k: f"{v.item():.2e}" for k, v in errs.items()})
    assert all(v < 1e-10 for v in errs.values())


def test_lattice_shift_invariance():
    m = _module()
    h, pos, g, cell, pbc, q = _batch()
    base = m(h, pos, g, cell, pbc, q)
    new_cell = cell.clone()
    new_cell[0, :, 0] = cell[0, :, 0] + cell[0, :, 1]  # basis change, same lattice
    new_cell[1, :, 2] = cell[1, :, 2] - 2 * cell[1, :, 0]
    moved = pos.clone()
    moved[g == 0] += cell[0, :, 1] - 3 * cell[0, :, 2]
    moved[g == 1] += 2 * cell[1, :, 0]
    err = (m(h, moved, g, new_cell, pbc, q) - base).abs().max().item()
    print(f"lattice shift max abs error: {err:.3e}")
    assert err < 1e-10


def test_force_matches_finite_difference():
    m = _module()
    h, pos, g, cell, pbc, q = _batch()
    w = torch.randn(h.shape, generator=torch.Generator().manual_seed(5), dtype=torch.float64)

    def energy(x):
        return (m(h, x, g, cell, pbc, q) * w).sum()

    x = pos.clone().requires_grad_(True)
    grad = torch.autograd.grad(energy(x), x)[0]
    eps = 1e-6
    fd = torch.zeros_like(pos)
    for a, c in itertools.product(range(pos.shape[0]), range(3)):
        d = torch.zeros_like(pos)
        d[a, c] = eps
        fd[a, c] = (energy(pos + d) - energy(pos - d)) / (2 * eps)
    err = (grad - fd).abs().max().item()
    print(f"L2 max abs error autograd vs finite difference: {err:.3e} (max |grad| {grad.abs().max().item():.3e})")
    assert err < 1e-7 * max(1.0, grad.abs().max().item())


def test_aperiodic_update_depends_on_far_atom():
    m = _module()
    h = torch.randn(2, F, dtype=torch.float64)
    cell, pbc = torch.zeros(1, 3, 3, dtype=torch.float64), torch.zeros(1, 3, dtype=torch.bool)
    q, g = torch.zeros(1, dtype=torch.float64), torch.zeros(2, dtype=torch.long)
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 40.0]], dtype=torch.float64)
    moved = pos + torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]], dtype=torch.float64)
    assert (m(h, pos, g, cell, pbc, q) - m(h, moved, g, cell, pbc, q)).abs().max() > 1e-8
