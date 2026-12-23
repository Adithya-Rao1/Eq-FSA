from __future__ import annotations

import functools
import importlib.util

import numpy as np
import pytest

pytest.importorskip("ase")
pytestmark = pytest.mark.skipif(importlib.util.find_spec("metatrain") is None, reason="metatrain not installed")

import torch  # noqa: E402
from ase import Atoms  # noqa: E402

from baselines.trainers import lorem_wrapper as lw  # noqa: E402
from baselines.trainers.lorem_fixture import CELL_EDGE, SPECIES, TINY_MODEL, logged_epochs, write_tiny_export  # noqa: E402

CUTOFF = 5.0
FAR = 8.0  # beyond the short-range cutoff
NOISE = 0.2  # std of the weight noise that makes the "noisy" variant depend strongly on geometry
VARIANTS = ("trained", "noisy")


def _train(data_dir, run_dir, epochs, seed=0, extra=()):
    argv = ["--data-dir", str(data_dir), "--run-dir", str(run_dir), "--seed", str(seed), "--device", "cpu", "--epochs", str(epochs),
            "--precision", "64", *[f"--{k.replace('_', '-')}={v}" for k, v in TINY_MODEL.items()], *extra]
    return lw.main(argv)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("lorem_phys")
    write_tiny_export(str(root / "data"))
    assert _train(root / "data", root / "run", epochs=2) == 0
    return str(root / "run")


def _checkpoint_calculator(run, zero_long_range=False):
    from metatomic_ase import MetatomicCalculator
    from metatrain.utils.io import load_model

    model = load_model(f"{run}/model.ckpt")
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for p in model.core.parameters():
            p.add_(NOISE * torch.randn(p.shape, generator=gen, dtype=p.dtype))
        if zero_long_range:  # no charges, hence no long-range channel
            for module in (model.core.lr.scalar_charge_mlp[-1], model.core.lr.spherical_charge_dense):
                for p in module.parameters():
                    p.zero_()
    return MetatomicCalculator(model.export(), device="cpu", check_consistency=False)


@functools.lru_cache(maxsize=None)
def _calculator(run, variant, zero_long_range):
    # trained: the exported model.pt; noisy: the trained checkpoint plus Gaussian weight noise
    return lw.load_calculator(run, "cpu") if variant == "trained" else _checkpoint_calculator(run, zero_long_range)


def _eval(run, atoms, variant="trained", zero_long_range=False):
    atoms = atoms.copy()
    atoms.calc = _calculator(run, variant, zero_long_range)
    return atoms.get_potential_energy(), atoms.get_forces()


def _atoms(seed=0, periodic=False, edge=CELL_EDGE):
    pos = np.random.default_rng(seed).normal(scale=0.9, size=(len(SPECIES), 3)) + np.arange(len(SPECIES))[:, None] * 0.7
    return Atoms(numbers=SPECIES, positions=pos, cell=np.eye(3) * edge if periodic else None, pbc=periodic)


def _rotation(seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else q * np.array([1, 1, -1])


@pytest.mark.parametrize("variant", VARIANTS)
def test_cell_and_pbc_reach_the_model(run, variant):
    e_mol, f_mol = _eval(run, _atoms(0, False), variant)
    e_per, f_per = _eval(run, _atoms(0, True), variant)
    e_big, _ = _eval(run, _atoms(0, True, edge=CELL_EDGE + 2.0), variant)
    print(f"{variant}: molecule {e_mol:.8f} eV, periodic {CELL_EDGE} A cell {e_per:.8f} eV, {CELL_EDGE + 2.0} A cell {e_big:.8f} eV, max force change {abs(f_mol - f_per).max():.3e}")
    assert abs(e_mol - e_per) > 1e-6 and abs(e_per - e_big) > 1e-6 and abs(f_mol - f_per).max() > 1e-6


def test_partially_periodic_cell_is_rejected(run):
    atoms = _atoms(0, True)
    atoms.pbc = [True, True, False]
    with pytest.raises(Exception, match="(?i)periodic"):
        _eval(run, atoms)


def test_total_charge_tag_is_not_an_input(run):
    a, b = _atoms(1, True), _atoms(1, True)
    b.info["total_charge"] = 2.0
    assert _eval(run, a)[0] == _eval(run, b)[0]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("periodic", [False, True])
def test_l1_energy_invariance(run, periodic, variant):
    base = _atoms(2, periodic)
    e0 = _eval(run, base, variant)[0]
    rot, shift = _rotation(5), np.array([0.3, -1.1, 2.4])
    rotated = base.copy()
    rotated.set_positions(base.positions @ rot.T + shift)
    if periodic:
        rotated.set_cell(base.cell.array @ rot.T)
    out = {"rotation+translation": _eval(run, rotated, variant)[0], "permutation": _eval(run, base[[3, 0, 4, 2, 1]], variant)[0]}
    if periodic:
        shifted = base.copy()
        shifted.positions[1] += base.cell.array[0] - 2 * base.cell.array[2]
        out["lattice-vector shift"] = _eval(run, shifted, variant)[0]
    errs = {k: abs(v - e0) for k, v in out.items()}
    print(f"{variant} periodic={periodic}: E={e0:.8f} eV; " + ", ".join(f"{k} {v:.3e} eV" for k, v in errs.items()))
    assert max(errs.values()) < 1e-9, errs


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("periodic", [False, True])
def test_l2_force_is_minus_the_finite_difference_energy_gradient(run, periodic, variant):
    base, h = _atoms(3, periodic), 1e-4
    _, forces = _eval(run, base, variant)
    fd = np.zeros_like(forces)
    for i in range(len(base)):
        for k in range(3):
            plus, minus = base.copy(), base.copy()
            plus.positions[i, k] += h
            minus.positions[i, k] -= h
            fd[i, k] = -(_eval(run, plus, variant)[0] - _eval(run, minus, variant)[0]) / (2 * h)
    err = abs(forces - fd).max()
    print(f"{variant} periodic={periodic}: max |F - F_fd| = {err:.3e} eV/A (max |F| = {abs(forces).max():.3e})")
    assert err < 1e-7


@pytest.mark.parametrize("periodic", [False, True])
def test_l3_long_range_force_beyond_cutoff_and_exact_zero_without_it(run, periodic):
    atoms = Atoms(numbers=[8, 1], positions=[[0.0, 0.0, 0.0], [FAR, 0.3, 0.2]], cell=np.eye(3) * 3 * FAR if periodic else None, pbc=periodic)
    _, on = _eval(run, atoms, "noisy")
    _, off = _eval(run, atoms, "noisy", zero_long_range=True)
    print(f"periodic={periodic}, pair at {FAR} A > cutoff {CUTOFF} A: |F| long-range on {np.linalg.norm(on, axis=1)}, off {np.linalg.norm(off, axis=1)}")
    assert np.linalg.norm(on, axis=1).min() > 1e-8
    assert np.all(off == 0.0)


def test_l10_tiny_overfit_loss_falls(tmp_path):
    write_tiny_export(str(tmp_path / "data"), seed=1, n_train=8, n_val=2, n_test=2)
    assert _train(tmp_path / "data", tmp_path / "run", epochs=60, extra=["--lr=3e-3", "--batch-size=8"]) == 0
    rows = logged_epochs(str(tmp_path / "run"))
    first, last = rows[0][2], rows[-1][2]
    print(f"training loss epoch {rows[0][0]}: {first:.4e} -> epoch {rows[-1][0]}: {last:.4e} (ratio {last / first:.3f}); every 10th: {[f'{r[2]:.3e}' for r in rows[::10]]}")
    assert last < 0.5 * first
