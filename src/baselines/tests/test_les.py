"""LES add-on: L1 invariances, L2 forces, L5 gate, L6 reach, L11 naive loop reference, and a cross-check against the reference les package."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from baselines.longrange.addons.les import COULOMB_EV_ANGSTROM, LatentEwald, LesConfig, isolated_energy, periodic_energy  # noqa: E402

DT = torch.float64
FEATURES = 6
CELL = torch.tensor([[6.0, 1.0, 0.5], [0.0, 5.5, 0.8], [0.0, 0.0, 7.0]], dtype=DT)  # lattice vectors as columns


def _system(seed=0, n_graphs=2, n_atoms=5):
    g = torch.Generator().manual_seed(seed)
    n = n_graphs * n_atoms
    pos = torch.rand(n, 3, generator=g, dtype=DT) * 5.0
    feats = torch.randn(n, FEATURES, generator=g, dtype=DT)
    graph = torch.arange(n_graphs).repeat_interleave(n_atoms)
    cell = CELL[None].repeat(n_graphs, 1, 1)
    return feats, pos, graph, cell


def _addon(cfg=None, seed=0):
    torch.manual_seed(seed)
    return LatentEwald(FEATURES, cfg or LesConfig()).to(DT)


def _energy(addon, feats, pos, graph, cell, periodic):
    n_graphs = cell.shape[0]
    pbc = torch.full((n_graphs, 3), periodic, dtype=torch.bool)
    return addon(feats, pos, graph, cell, pbc, torch.zeros(n_graphs, dtype=DT))


def _rotation(seed=1):
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(seed), dtype=DT))
    return q * torch.sign(torch.linalg.det(q))


def naive_periodic(q, pos, graph, cell, cfg):
    out = []
    kc = 2.0 * math.pi / cfg.dl
    for b in range(cell.shape[0]):
        a = cell[b]
        rec = 2.0 * math.pi * torch.linalg.inv(a).T
        vol = abs(float(torch.linalg.det(a)))
        idx = (graph == b).nonzero().squeeze(-1).tolist()
        total = 0.0
        n_max = int(kc * float(a.norm(dim=0).max()) / (2.0 * math.pi)) + 1
        for n0 in range(-n_max, n_max + 1):
            for n1 in range(-n_max, n_max + 1):
                for n2 in range(-n_max, n_max + 1):
                    k = rec @ torch.tensor([n0, n1, n2], dtype=DT)
                    k2 = float(k @ k)
                    if k2 == 0.0 or k2 > kc * kc:
                        continue
                    re = sum(float(q[i]) * math.cos(float(k @ pos[i])) for i in idx)
                    im = sum(float(q[i]) * math.sin(float(k @ pos[i])) for i in idx)
                    total += math.exp(-cfg.sigma**2 * k2 / 2.0) / k2 * (re * re + im * im)
        e = cfg.coulomb_constant * 2.0 * math.pi / vol * total
        if cfg.remove_self_interaction:
            e -= cfg.coulomb_constant * sum(float(q[i]) ** 2 for i in idx) / (cfg.sigma * math.sqrt(2.0 * math.pi))
        out.append(e)
    return torch.tensor(out, dtype=DT)


def naive_isolated(q, pos, graph, num_graphs, cfg):
    out = []
    for b in range(num_graphs):
        idx = (graph == b).nonzero().squeeze(-1).tolist()
        e = 0.0
        for i in idx:
            for j in idx:
                if i != j:
                    r = float((pos[i] - pos[j]).norm())
                    e += 0.5 * cfg.coulomb_constant * float(q[i] * q[j]) * math.erf(r / (math.sqrt(2.0) * cfg.sigma)) / r
            if not cfg.remove_self_interaction:
                e += cfg.coulomb_constant * float(q[i]) ** 2 / (cfg.sigma * math.sqrt(2.0 * math.pi))
        out.append(e)
    return torch.tensor(out, dtype=DT)


@pytest.mark.parametrize("remove_self", [False, True])
def test_vectorized_periodic_and_isolated_energy_equal_naive_loops(remove_self):
    cfg = LesConfig(remove_self_interaction=remove_self)
    feats, pos, graph, cell = _system()
    addon = _addon(cfg)
    q = addon.latent_charges(feats)
    fast_p, fast_i = periodic_energy(q, pos, graph, cell, cfg), isolated_energy(q, pos, graph, 2, cfg)
    slow_p, slow_i = naive_periodic(q, pos, graph, cell, cfg), naive_isolated(q, pos, graph, 2, cfg)
    err_p, err_i = float((fast_p - slow_p).abs().max()), float((fast_i - slow_i).abs().max())
    print(f"L11 remove_self={remove_self}: periodic max abs diff {err_p:.3e} (E ~ {float(slow_p.abs().max()):.3e}), isolated {err_i:.3e}")
    assert err_p < 1e-12 * max(1.0, float(slow_p.abs().max()))
    assert err_i < 1e-12 * max(1.0, float(slow_i.abs().max()))


@pytest.mark.parametrize("periodic", [True, False])
def test_energy_invariant_to_rotation_translation_permutation_and_lattice_shift(periodic):
    addon = _addon()
    feats, pos, graph, cell = _system()
    base = _energy(addon, feats, pos, graph, cell, periodic)
    rot = _rotation()
    shift = torch.tensor([0.7, -1.3, 2.1], dtype=DT)
    perm = torch.randperm(pos.shape[0], generator=torch.Generator().manual_seed(2))
    lattice = pos.clone()
    lattice[2] = lattice[2] + CELL @ torch.tensor([1.0, -1.0, 2.0], dtype=DT)
    errors = {
        "rotation": _energy(addon, feats, pos @ rot.T, graph, rot @ cell, periodic),
        "translation": _energy(addon, feats, pos + shift, graph, cell, periodic),
        "permutation": _energy(addon, feats[perm], pos[perm], graph[perm], cell, periodic),
    }
    if periodic:
        errors["lattice shift"] = _energy(addon, feats, lattice, graph, cell, periodic)
    for name, e in errors.items():
        err = float((e - base).abs().max())
        print(f"L1 periodic={periodic} {name}: max abs diff {err:.3e} (E ~ {float(base.abs().max()):.3e})")
        assert err < 1e-11 * max(1.0, float(base.abs().max()))


@pytest.mark.parametrize("periodic", [True, False])
def test_force_equals_minus_finite_difference_gradient(periodic):
    addon = _addon()
    feats, pos, graph, cell = _system(n_graphs=1)
    pos = pos.clone().requires_grad_(True)
    energy = _energy(addon, feats, pos, graph, cell, periodic).sum()
    force = -torch.autograd.grad(energy, pos)[0]
    h, worst = 1e-5, 0.0
    for i in range(pos.shape[0]):
        for c in range(3):
            plus, minus = pos.detach().clone(), pos.detach().clone()
            plus[i, c] += h
            minus[i, c] -= h
            fd = -(_energy(addon, feats, plus, graph, cell, periodic) - _energy(addon, feats, minus, graph, cell, periodic)).sum() / (2 * h)
            worst = max(worst, abs(float(fd - force[i, c])))
    print(f"L2 periodic={periodic}: max |F - F_fd| = {worst:.3e}, max |F| = {float(force.abs().max()):.3e}")
    assert worst < 1e-7 * max(1.0, float(force.abs().max()))


def test_strain_derivative_of_the_periodic_energy_matches_finite_difference():
    addon = _addon()
    feats, pos, graph, cell = _system(n_graphs=1)
    direction = torch.randn(3, 3, generator=torch.Generator().manual_seed(7), dtype=DT)
    direction = 0.5 * (direction + direction.T)

    def strained(eps):
        sym = 0.5 * (eps + eps.T)
        return _energy(addon, feats, pos + pos @ sym, graph, cell + sym @ cell[0], True).sum()

    eps = torch.zeros(3, 3, dtype=DT, requires_grad=True)
    exact = float((torch.autograd.grad(strained(eps), eps)[0] * direction).sum())
    h = 1e-5
    fd = float(strained(h * direction) - strained(-h * direction)) / (2 * h)
    print(f"strain derivative: autograd {exact:.10e}, finite difference {fd:.10e}, diff {abs(exact - fd):.3e}")
    assert abs(exact - fd) < 1e-8 * max(1.0, abs(fd))


def test_gate_off_returns_exact_zero_and_gate_on_does_not():
    addon = _addon()
    feats, pos, graph, cell = _system()
    assert float(_energy(addon, feats, pos, graph, cell, True).abs().min()) > 0
    addon.enabled = False
    for periodic in (True, False):
        out = _energy(addon, feats, pos, graph, cell, periodic)
        assert out.shape == (2,) and torch.count_nonzero(out) == 0


def test_mixed_batch_equals_graphs_evaluated_alone():
    addon = _addon()
    feats, pos, graph, cell = _system()
    pbc = torch.tensor([[True] * 3, [False] * 3])
    both = addon(feats, pos, graph, cell, pbc, torch.zeros(2, dtype=DT))
    per = _energy(addon, feats, pos, graph, cell, True)
    iso = _energy(addon, feats, pos, graph, cell, False)
    print(f"mixed batch: periodic diff {float(both[0] - per[0]):.3e}, isolated diff {float(both[1] - iso[1]):.3e}")
    assert torch.allclose(both, torch.stack([per[0], iso[1]]), rtol=1e-13, atol=1e-13)


def test_dimer_beyond_any_cutoff_still_feels_a_force():
    addon = _addon()
    feats = torch.randn(2, FEATURES, dtype=DT, generator=torch.Generator().manual_seed(4))
    pos = torch.tensor([[0.0, 0.0, 0.0], [12.0, 0.0, 0.0]], dtype=DT, requires_grad=True)
    graph = torch.zeros(2, dtype=torch.long)
    for periodic, size in ((False, 0.0), (True, 40.0)):
        cell = (size * torch.eye(3, dtype=DT))[None]
        force = -torch.autograd.grad(_energy(addon, feats, pos, graph, cell, periodic).sum(), pos)[0]
        print(f"L6 periodic={periodic}: |F| on the dimer at 12 A = {float(force.norm(dim=-1).max()):.3e}")
        assert float(force.norm(dim=-1).min()) > 1e-8


def _reference_les():
    candidates = [os.environ.get("LES_REF_SRC", ""), str(Path.home() / "eqfsa/work/lesref/les/src")]
    path = next((c for c in candidates if c and (Path(c) / "les").is_dir()), None)
    if path is None:
        pytest.skip("reference les package not available")
    sys.path.insert(0, path)
    from les import Les

    return Les


@pytest.mark.parametrize("remove_self", [False, True])
@pytest.mark.parametrize("periodic", [True, False])
def test_latent_ewald_energy_matches_reference_les_package(periodic, remove_self):
    Les = _reference_les()
    feats, pos, graph, cell = _system(seed=5)
    addon = _addon(LesConfig(remove_self_interaction=remove_self))
    q = addon.latent_charges(feats)
    ref = Les({"use_atomwise": False, "is_periodic": periodic, "sigma": 1.0, "dl": 2.0, "remove_self_interaction": remove_self}).double()
    ref_cell = cell.transpose(-1, -2) if periodic else torch.zeros_like(cell)
    e_ref = ref(positions=pos, cell=ref_cell, latent_charges=q, batch=graph)["E_lr"]
    mine = _energy(addon, feats, pos, graph, cell, periodic)
    rel_default = float((mine - e_ref).abs().max() / e_ref.abs().max())
    # the reference hard-codes 1/(2 eps0) = 90.4756 e^2/(eV A); with that constant the two sums are the same arithmetic
    matched = LatentEwald(FEATURES, LesConfig(remove_self_interaction=remove_self, coulomb_constant=ref.ewald.norm_factor / (2.0 * math.pi))).to(DT)
    matched.load_state_dict(addon.state_dict())
    rel_matched = float((_energy(matched, feats, pos, graph, cell, periodic) - e_ref).abs().max() / e_ref.abs().max())
    print(f"reference les, periodic={periodic} remove_self={remove_self}: relative diff {rel_default:.3e} (CODATA constant {COULOMB_EV_ANGSTROM}), "
          f"{rel_matched:.3e} (reference constant), E_ref = {e_ref.tolist()}")
    assert rel_matched < 1e-10
    assert rel_default < 1e-6
