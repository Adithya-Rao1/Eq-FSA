"""L1, L2, L5, L6, L10 for MACE with Ewald message passing on tiny synthetic structures."""
from __future__ import annotations

import copy
import glob
import itertools
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ase")
mace = pytest.importorskip("mace")

from ase import Atoms  # noqa: E402
from e3nn import o3  # noqa: E402
from mace import data, modules, tools  # noqa: E402

from baselines.export.extxyz import write_extxyz  # noqa: E402
from baselines.longrange.addons.ewald_mp import EwaldMPConfig  # noqa: E402
from baselines.trainers import mace_ewald as me  # noqa: E402

R_MAX = 4.0
Z_TABLE = tools.AtomicNumberTable([1, 6, 8, 29])
CFG = EwaldMPConfig(k_cutoff=1.2, n_rbf=6, n_shells=12)
OFF = EwaldMPConfig(k_cutoff=1.2, n_rbf=6, n_shells=12, enabled=False)


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _base(seed=0):
    torch.manual_seed(seed)
    block = modules.interaction_classes["RealAgnosticResidualInteractionBlock"]
    return modules.ScaleShiftMACE(
        r_max=R_MAX, num_bessel=6, num_polynomial_cutoff=5, max_ell=2, interaction_cls=block, interaction_cls_first=block, num_interactions=2,
        num_elements=len(Z_TABLE), hidden_irreps=o3.Irreps("8x0e+8x1o"), MLP_irreps=o3.Irreps("8x0e"), atomic_energies=np.zeros(len(Z_TABLE)),
        avg_num_neighbors=4.0, atomic_numbers=Z_TABLE.zs, correlation=2, gate=torch.nn.functional.silu, atomic_inter_scale=1.0, atomic_inter_shift=0.0,
    )


def _molecules(seed=2):
    rng = np.random.default_rng(seed)
    return [Atoms("COHH", positions=rng.normal(size=(4, 3)) * 1.2), Atoms("OHH", positions=rng.normal(size=(3, 3)))]


def _crystals(seed=3):
    rng = np.random.default_rng(seed)
    cell = np.array([[4.9, 0.0, 0.0], [0.9, 4.6, 0.0], [0.3, 0.6, 5.2]])
    return [Atoms("Cu2O2", scaled_positions=rng.uniform(size=(4, 3)), cell=cell, pbc=True), Atoms("CuO", scaled_positions=rng.uniform(size=(2, 3)), cell=cell * 1.1, pbc=True)]


def _run(model, structures):
    configs = [data.config_from_atoms(a) for a in structures]
    ds = [data.AtomicData.from_config(c, z_table=Z_TABLE, cutoff=R_MAX) for c in configs]
    batch = next(iter(tools.torch_geometric.dataloader.DataLoader(ds, batch_size=len(ds), shuffle=False)))
    out = model(batch.to_dict(), compute_force=True)
    return out["energy"].detach(), out["forces"].detach()


def _ewald(base, cfg=CFG, periodic=False):
    return me.attach_ewald(copy.deepcopy(base), cfg, periodic)


def test_gate_off_equals_base_model_bit_for_bit():
    base = _base()
    for periodic, atoms in ((False, _molecules()), (True, _crystals())):
        model = _ewald(base, OFF, periodic)
        _run(base, atoms)  # the first call of a fresh MACE differs from later calls in the last bit
        e0, f0 = _run(base, atoms)
        e1, f1 = _run(model, atoms)
        assert torch.equal(e0, e1) and torch.equal(f0, f1)
        model.products[0].ewald.enabled = model.products[1].ewald.enabled = True
        assert not torch.equal(_run(model, atoms)[0], e0)


@pytest.mark.parametrize("periodic", [False, True])
def test_energy_invariances(periodic):
    model, atoms = _ewald(_base(), CFG, periodic), _crystals() if periodic else _molecules()
    e, f = _run(model, atoms)
    q, r = np.linalg.qr(np.random.default_rng(4).normal(size=(3, 3)))
    rot = q * np.sign(np.diag(r))
    rotated, shifted, permuted, relattice = (copy.deepcopy(atoms) for _ in range(4))
    for a in rotated:
        a.set_cell(a.cell.array @ rot.T)
        a.set_positions(a.positions @ rot.T)
    for a in shifted:
        a.translate([0.7, -1.9, 2.3])
    for k, a in enumerate(permuted):
        permuted[k] = a[list(reversed(range(len(a))))]
    errs = {"rotation": (_run(model, rotated)[0] - e).abs().max(), "translation": (_run(model, shifted)[0] - e).abs().max(),
            "permutation": (_run(model, permuted)[0] - e).abs().max()}
    if periodic:
        cell = relattice[0].cell.array.copy()
        relattice[0].set_positions(relattice[0].positions + cell[1] - 2 * cell[2])
        cell[0] = cell[0] + cell[1]
        relattice[0].set_cell(cell, scale_atoms=False)
        errs["lattice shift"] = (_run(model, relattice)[0] - e).abs().max()
    print(f"periodic={periodic}", {k: f"{v.item():.2e}" for k, v in errs.items()})
    assert all(v < 1e-9 for v in errs.values())


@pytest.mark.parametrize("periodic", [False, True])
def test_force_equals_minus_finite_difference_energy_gradient(periodic):
    model, atoms = _ewald(_base(), CFG, periodic), _crystals() if periodic else _molecules()
    _, forces = _run(model, atoms)
    offsets = np.cumsum([0] + [len(a) for a in atoms])
    eps, worst = 1e-5, 0.0
    for graph, c in itertools.product(range(2), range(3)):
        for atom in range(len(atoms[graph])):
            e = []
            for sign in (1, -1):
                moved = copy.deepcopy(atoms)
                pos = moved[graph].positions.copy()
                pos[atom, c] += sign * eps
                moved[graph].set_positions(pos)
                e.append(_run(model, moved)[0][graph].item())
            worst = max(worst, abs(-(e[0] - e[1]) / (2 * eps) - forces[offsets[graph] + atom, c].item()))
    print(f"L2 periodic={periodic}: max abs error force vs -dE/dx {worst:.3e} (max |F| {forces.abs().max().item():.3e})")
    assert worst < 1e-7


def test_dimer_beyond_receptive_field_has_zero_force_only_without_ewald():
    base = _base()
    dimer = Atoms("OO", positions=[[0, 0, 0], [0, 0, 30.0]])  # receptive field is 2 x R_MAX = 8 A
    f_short, f_long = _run(base, [dimer])[1], _run(_ewald(base), [dimer])[1]
    print(f"L6 dimer force at 30 A: short-range {f_short.abs().max().item():.3e}, Ewald-MP {f_long.abs().max().item():.3e}")
    assert torch.count_nonzero(f_short) == 0 and f_long.abs().max() > 1e-8


def test_tiny_overfit_of_eight_frames_lowers_the_loss():
    rng = np.random.default_rng(0)
    frames = [Atoms("CHHO", positions=rng.normal(size=(4, 3)) * 1.1) for _ in range(8)]
    e_t, f_t = torch.tensor(rng.normal(size=8)), torch.tensor(rng.normal(size=(32, 3)) * 0.5)
    model = _ewald(_base())
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(80):
        opt.zero_grad()
        configs = [data.config_from_atoms(a) for a in frames]
        ds = [data.AtomicData.from_config(c, z_table=Z_TABLE, cutoff=R_MAX) for c in configs]
        batch = next(iter(tools.torch_geometric.dataloader.DataLoader(ds, batch_size=8, shuffle=False)))
        out = model(batch.to_dict(), training=True, compute_force=True)
        loss = ((out["energy"] - e_t) ** 2).mean() + ((out["forces"] - f_t) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    print(f"L10 MACE-Ewald overfit loss: step 0 {losses[0]:.4f}, step 20 {losses[20]:.4f}, step 79 {losses[-1]:.4f}")
    assert losses[-1] < 0.5 * losses[0]


def test_command_launches_through_this_module_and_keeps_the_wrapper_arguments():
    cmd = me.build_command("D", "R", 7, ewald=OFF, periodic=True, device="cpu", epochs=3)
    at = cmd.index("baselines.trainers.mace_ewald")
    assert cmd[at - 1] == "-m" and cmd[at + 1] == me.LAUNCH_FLAG and "mace.cli.run_train" not in cmd
    s = " ".join(cmd)
    assert "--ewald-gate off" in s and "--ewald-periodic" in cmd and "--name mace_ewald" in s and "--seed 7" in s and "--restart_latest" in cmd


def _frames(tmp_path):
    g = np.random.default_rng(0)
    d = tmp_path / "data"
    for name, n in (("train", 8), ("val", 3), ("test", 3)):
        rows = [{"atomic_numbers": [8, 1, 1], "positions": g.normal(scale=0.8, size=(3, 3)), "energy": float(-10 + g.normal()), "forces": g.normal(size=(3, 3))}
                for _ in range(n)]
        write_extxyz(str(d / f"{name}.xyz"), rows)
    return str(d)


def test_native_trainer_runs_with_ewald_and_the_calculator_loads(tmp_path, monkeypatch):
    import baselines

    monkeypatch.setenv("PYTHONPATH", os.path.dirname(os.path.dirname(os.path.abspath(baselines.__file__))))
    run = str(tmp_path / "run")
    rc = me.run(_frames(tmp_path), run, 0, ewald=CFG, device="cpu", epochs=4, batch_size=4, r_max=3.0, num_channels=8, max_l=1, forces_weight=10.0)
    assert rc == 0 and os.path.exists(me.final_model_path(run))
    model = torch.load(me.final_model_path(run), map_location="cpu", weights_only=False)
    assert all(isinstance(p, me.EwaldProduct) for p in model.products)
    for log in glob.glob(os.path.join(run, "logs", "*train.txt")):
        print("\n".join(line for line in open(log).read().splitlines() if "loss" in line.lower())[-1500:])
    atoms = Atoms("OHH", positions=np.random.default_rng(1).normal(scale=0.8, size=(3, 3)))
    atoms.calc = me.load_calculator(me.final_model_path(run), device="cpu")
    assert np.isfinite(atoms.get_potential_energy())
