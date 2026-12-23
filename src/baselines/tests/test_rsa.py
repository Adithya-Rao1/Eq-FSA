"""L1, L2, L11 and linear scaling for the reciprocal-space attention add-on, plus the non-periodic padded cell."""
from __future__ import annotations

import itertools
import math
import time

import pytest

torch = pytest.importorskip("torch")

from baselines.contract.conformance import _random_rotation, make_test_batch  # noqa: E402
from baselines.longrange.addons.rsa import (  # noqa: E402
    ReciprocalSpaceAttention, RSAConfig, _SymEig, effective_cell, fourier_attention, mode_grid,
)

DT = torch.float64
TOL = 1e-12
N_FEAT = 6
CFG = RSAConfig(hidden=8, k_cutoff=3.0, n_rbf=4, spectral_hidden=8, box_min=10.0, box_pad=4.0)


def _module(cfg=CFG, seed=0):
    torch.manual_seed(seed)
    m = ReciprocalSpaceAttention(N_FEAT, cfg).to(DT)
    with torch.no_grad():
        m.gate.bias.fill_(0.5)  # gate well away from 0 so the update is O(1)
    return m


def _call(m, b, feats, pos=None, cell=None, gi=None):
    return m(feats, b.positions if pos is None else pos, b.graph_index if gi is None else gi, b.cell if cell is None else cell, b.pbc, b.charge)


def _rel(a, b):
    return float((a - b).abs().max().detach() / b.abs().max().detach().clamp_min(1.0))


@pytest.fixture(scope="module")
def setup():
    b = make_test_batch(DT)
    feats = torch.randn(b.positions.shape[0], N_FEAT, generator=torch.Generator().manual_seed(5), dtype=DT)
    return b, feats, _module()


def test_mode_grid_matches_brute_force_enumeration():
    cell = make_test_batch(DT).cell[:1]
    kv, mask = mode_grid(cell, CFG.k_cutoff)
    recip = 2 * math.pi * torch.linalg.inv(cell[0]).T
    want = set()
    for n in itertools.product(range(-4, 5), repeat=3):
        k = recip @ torch.tensor(n, dtype=DT)
        if 0 < k.norm() <= CFG.k_cutoff and n > (0, 0, 0):
            want.add(n)
    got = {tuple(int(x) for x in torch.round(cell[0].T @ k / (2 * math.pi))) for k in kv[0][mask[0]]}
    print("modes:", len(got), "brute force:", len(want))
    assert got == want


def test_fourier_attention_equals_naive_pair_loop():
    g = torch.Generator().manual_seed(1)
    n, d, dv, nb = 7, 3, 4, 2
    gi = torch.tensor([0, 1, 0, 0, 1, 1, 0])
    pos = torch.randn(n, 3, generator=g, dtype=DT) * 3
    kv, mask = mode_grid(make_test_batch(DT).cell[:nb], 2.5)
    q, k = torch.rand(n, d, generator=g, dtype=DT) + 0.1, torch.rand(n, d, generator=g, dtype=DT) + 0.1
    v = torch.randn(n, dv, generator=g, dtype=DT)
    w = torch.rand(nb, kv.shape[1], d, generator=g, dtype=DT) * mask[..., None]
    got = fourier_attention(q, k, v, pos, gi, kv, w, 1e-6)
    want = torch.zeros(n, dv, dtype=DT)
    for m in range(n):
        den = sum((q[m] * k[j]).sum() for j in range(n) if gi[j] == gi[m])
        for j in range(n):
            if gi[j] != gi[m]:
                continue
            for mode in range(kv.shape[1]):
                phase = torch.cos(kv[gi[m], mode] @ (pos[m] - pos[j]))
                want[m] += (q[m] * w[gi[m], mode] * k[j]).sum() * v[j] * phase
        want[m] /= den + 1e-6
    err = _rel(got, want)
    print("L11 vectorized vs naive pairs x modes, max rel error:", err)
    assert err < TOL


def test_module_matches_naive_reference_on_a_periodic_cell(setup):
    b, feats, m = setup
    sel = b.graph_index == 0
    pos, f = b.positions[sel], feats[sel]
    gi = torch.zeros(pos.shape[0], dtype=torch.long)
    got = m(f, pos, gi, b.cell[:1], b.pbc[:1], b.charge[:1])
    kv, mask = mode_grid(b.cell[:1], CFG.k_cutoff)
    w = m.spectral_weights(kv, mask)[0]
    q, k = torch.nn.functional.elu(m.query(f)) + 1, torch.nn.functional.elu(m.key(f)) + 1
    v = m.value(f) + m.charge_value((b.charge[:1] / pos.shape[0])[gi, None])
    attn = torch.zeros_like(v)
    for i in range(pos.shape[0]):
        for j in range(pos.shape[0]):
            for mode in range(kv.shape[1]):
                if mask[0, mode]:
                    attn[i] += (q[i] * w[mode] * k[j]).sum() * v[j] * torch.cos(kv[0, mode] @ (pos[i] - pos[j]))
        attn[i] /= (q[i] * k.sum(0)).sum() + CFG.eps
    lr = m.out(torch.nn.functional.silu(m.norm(torch.exp(m.log_scale) * attn)))
    want = torch.sigmoid(m.gate(torch.cat([f, lr], -1))) * (lr - f)
    err = _rel(got, want)
    print("L11 module vs naive reference, max rel error:", err)
    assert err < TOL


def test_rotation_translation_permutation_lattice_shift_invariance(setup):
    b, feats, m = setup
    base = _call(m, b, feats)
    n = feats.shape[0]
    r = _random_rotation(DT, 1)
    errs = {"rotation": _rel(_call(m, b, feats, pos=b.positions @ r.T, cell=r @ b.cell), base)}
    errs["translation"] = _rel(_call(m, b, feats, pos=b.positions + torch.tensor([1.3, -0.7, 2.1], dtype=DT)), base)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(2))
    errs["permutation"] = _rel(_call(m, b, feats[perm], pos=b.positions[perm], gi=b.graph_index[perm]), base[perm])
    kk = torch.randint(-2, 3, (n, 3), generator=torch.Generator().manual_seed(3)).to(DT) * b.pbc[b.graph_index]
    errs["lattice_shift"] = _rel(_call(m, b, feats, pos=b.positions + torch.einsum("nij,nj->ni", b.cell[b.graph_index], kk)), base)
    print("L1 add-on output errors:", {k: f"{v:.2e}" for k, v in errs.items()})
    assert max(errs.values()) < TOL, errs


def test_energy_gradient_matches_finite_differences_on_all_three_graph_kinds(setup):
    b, feats, m = setup
    wgt = torch.randn(feats.shape, generator=torch.Generator().manual_seed(9), dtype=DT)

    def energy(pos):
        return (_call(m, b, feats, pos=pos) * wgt).sum()

    pos = b.positions.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(energy(pos), pos)
    fd, h = torch.zeros_like(grad), 1e-6
    for i, c in itertools.product(range(pos.shape[0]), range(3)):
        d = torch.zeros_like(pos)
        d[i, c] = h
        fd[i, c] = (energy(b.positions + d) - energy(b.positions - d)) / (2 * h)
    err = _rel(grad, fd)
    print("L2 autograd vs central finite difference, max rel error:", err, " grad scale:", float(grad.abs().max()))
    assert torch.isfinite(grad).all() and err < 1e-7


def test_gate_off_returns_exact_zeros(setup):
    b, feats, m = setup
    assert _call(m, b, feats).abs().max() > 1e-3
    m.set_gate(False)
    try:
        assert torch.count_nonzero(_call(m, b, feats)) == 0
    finally:
        m.set_gate(True)


def test_distant_atom_changes_the_update_beyond_any_cutoff():
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 14.0]], dtype=DT)
    cell, pbc, gi, q = torch.eye(3, dtype=DT)[None] * 30, torch.ones(1, 3, dtype=torch.bool), torch.zeros(2, dtype=torch.long), torch.zeros(1, dtype=DT)
    feats = torch.randn(2, N_FEAT, generator=torch.Generator().manual_seed(4), dtype=DT)
    m = _module()
    p = pos.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(m(feats, p, gi, cell, pbc, q)[0].sum(), p)
    print("d update_0 / d r_1 at 14 A:", float(g[1].abs().max()))
    assert g[1].abs().max() > 1e-6


def test_padded_cell_keeps_periodic_vectors_and_orthogonal_vacuum_axes():
    b = make_test_batch(DT)
    cell = effective_cell(b.positions, b.graph_index, b.cell, b.pbc, CFG.box_min, CFG.box_pad)
    assert torch.equal(cell[0], b.cell[0])
    assert torch.equal(cell[1][:, :2], b.cell[1][:, :2])
    assert abs(float(cell[1][:, 2] @ b.cell[1][:, 0])) < 1e-12 and abs(float(cell[1][:, 2] @ b.cell[1][:, 1])) < 1e-12
    gram = cell[2].T @ cell[2]
    assert torch.allclose(gram - torch.diag(torch.diagonal(gram)), torch.zeros(3, 3, dtype=DT), atol=1e-12)
    ext = (b.positions[b.graph_index == 2] - b.positions[b.graph_index == 2].mean(0))
    for a in range(3):
        axis = cell[2][:, a] / cell[2][:, a].norm()
        extent = float((ext @ axis).max() - (ext @ axis).min())
        assert float(cell[2][:, a].norm()) >= max(CFG.box_min, extent + CFG.box_pad) - 1e-12
    print("molecule box lengths:", [round(float(cell[2][:, a].norm()), 3) for a in range(3)])


def test_sym_eig_backward_matches_numerical_gradient_and_survives_degeneracy():
    g = torch.Generator().manual_seed(6)
    a = torch.randn(2, 3, 3, generator=g, dtype=DT)
    a = (a + a.mT).requires_grad_(True)
    c = torch.randn(2, 3, 3, generator=g, dtype=DT)

    def f(x):
        w, v = _SymEig.apply(x)
        return ((v @ torch.diag_embed(w * w) @ v.mT) * c).sum() + (torch.einsum("bij,bkj->bik", v, v) * c).sum() + (w * c[..., 0, 0].new_ones(2, 1)).sum()

    assert torch.autograd.gradcheck(lambda x: f(0.5 * (x + x.mT)), (a.detach().requires_grad_(True),), eps=1e-6, atol=1e-7)
    deg = torch.diag(torch.tensor([1.0, 1.0, 2.0], dtype=DT)).requires_grad_(True)
    w, v = _SymEig.apply(deg)
    (v[:, 0].sum() + w.sum()).backward()
    assert torch.isfinite(deg.grad).all()


def test_cost_is_linear_in_the_number_of_atoms():
    from torch.utils.flop_counter import FlopCounterMode

    m = _module()
    cell, pbc, q = torch.eye(3, dtype=DT)[None] * 20, torch.ones(1, 3, dtype=torch.bool), torch.zeros(1, dtype=DT)
    rows = []
    for n in (50, 100, 200, 400, 800):
        g = torch.Generator().manual_seed(n)
        pos, feats, gi = torch.rand(n, 3, generator=g, dtype=DT) * 20, torch.randn(n, N_FEAT, generator=g, dtype=DT), torch.zeros(n, dtype=torch.long)
        with FlopCounterMode(display=False) as fc:
            m(feats, pos, gi, cell, pbc, q)
        t0 = time.perf_counter()
        for _ in range(3):
            m(feats, pos, gi, cell, pbc, q)
        rows.append((n, fc.get_total_flops(), (time.perf_counter() - t0) / 3))
    slopes = [(f1 - f0) / (n1 - n0) for (n0, f0, _), (n1, f1, _) in zip(rows, rows[1:])]
    print("matmul flops per added atom:", slopes, " fixed (per-mode spectral filter) flops:", rows[0][1] - slopes[0] * rows[0][0])
    for (n0, _, t0), (n1, _, t1) in zip(rows, rows[1:]):
        print(f"N {n0}->{n1}: time x{t1 / t0:.2f}")
    assert max(slopes) - min(slopes) < 1e-9 * max(slopes)
