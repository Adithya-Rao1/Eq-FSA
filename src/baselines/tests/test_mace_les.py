"""MACE + LES glue: L1 invariances, L2 forces, L5 gate, L6 reach, L10 overfit, L11 column selection, stress, and the native-trainer route."""
from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip("ase")
torch = pytest.importorskip("torch")
mace = pytest.importorskip("mace")

import baselines  # noqa: E402
from ase import Atoms  # noqa: E402
from baselines.export.extxyz import write_extxyz  # noqa: E402
from baselines.longrange.addons.les import LesConfig  # noqa: E402
from baselines.trainers import mace_les as ml  # noqa: E402
from e3nn import o3  # noqa: E402
from mace import data, modules, tools  # noqa: E402
from mace.tools import torch_geometric  # noqa: E402

SRC = os.path.dirname(os.path.dirname(os.path.abspath(baselines.__file__)))
R_MAX = 3.0
Z_TABLE = tools.AtomicNumberTable([1, 8])
CELL = np.array([[6.5, 0.0, 0.0], [1.0, 6.0, 0.0], [0.5, 0.8, 7.0]])  # lattice vectors as rows (ASE)
HIDDEN = "6x0e+6x1o"


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _kwargs():
    return dict(
        r_max=R_MAX, num_bessel=6, num_polynomial_cutoff=5, max_ell=2,
        interaction_cls=modules.interaction_classes["RealAgnosticResidualInteractionBlock"],
        interaction_cls_first=modules.interaction_classes["RealAgnosticInteractionBlock"], num_interactions=2, num_elements=2,
        hidden_irreps=o3.Irreps(HIDDEN), MLP_irreps=o3.Irreps("6x0e"), gate=torch.nn.functional.silu, atomic_energies=np.zeros(2),
        avg_num_neighbors=4.0, atomic_numbers=[1, 8], correlation=2, atomic_inter_scale=1.0, atomic_inter_shift=0.0,
    )


def _les_model(seed=0, scale=1.0):
    torch.manual_seed(seed)
    return ml.ScaleShiftMACELES(les_config=LesConfig(output_scale=scale), **_kwargs())


def _base_from(les_model):
    base = modules.ScaleShiftMACE(**_kwargs())
    base.load_state_dict({k: v for k, v in les_model.state_dict().items() if not k.startswith("les.")})
    return base


def _atoms(seed=0, periodic=False, n=6):
    g = np.random.default_rng(seed)
    return Atoms(numbers=g.choice([1, 8], size=n), positions=g.uniform(0.0, 4.0, size=(n, 3)), cell=CELL if periodic else None, pbc=periodic)


def _batch(atoms_list):
    items = [data.AtomicData.from_config(data.config_from_atoms(a), z_table=Z_TABLE, cutoff=R_MAX) for a in atoms_list]
    return next(iter(torch_geometric.dataloader.DataLoader(items, batch_size=len(items), shuffle=False))).to_dict()


def _run(model, atoms_list, **kw):
    out = model(_batch(atoms_list), training=False, **kw)
    return out["energy"].detach(), out["forces"].detach(), out


def test_les_columns_are_exactly_the_0e_blocks_of_each_layer():
    model = _les_model()
    layer0 = model.products[0].linear.irreps_out.dim
    expected = list(range(6)) + [layer0 + i for i in range(6)]
    assert model.les_columns.tolist() == expected
    out = _run(model, [_atoms()])[2]
    assert out["node_feats"].shape[1] == layer0 + 6


@pytest.mark.parametrize("periodic", [False, True])
def test_energy_invariant_to_rotation_translation_permutation_and_lattice_shift(periodic):
    model = _les_model()
    a = _atoms(periodic=periodic)
    e0, *_ = _run(model, [a])
    rng = np.random.default_rng(3)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    cell = lambda c: c if periodic else None  # noqa: E731
    cases = {
        "rotation": Atoms(numbers=a.numbers, positions=a.positions @ q.T, cell=cell(a.cell.array @ q.T), pbc=periodic),
        "translation": Atoms(numbers=a.numbers, positions=a.positions + [0.4, -1.1, 2.3], cell=cell(a.cell.array), pbc=periodic),
    }
    perm = rng.permutation(len(a))
    cases["permutation"] = Atoms(numbers=a.numbers[perm], positions=a.positions[perm], cell=cell(a.cell.array), pbc=periodic)
    if periodic:
        shifted = a.copy()
        shifted.positions[1] += CELL.T @ np.array([1.0, -1.0, 1.0])
        cases["lattice shift"] = shifted
    for name, other in cases.items():
        err = float((_run(model, [other])[0] - e0).abs().max())
        print(f"L1 MACE-LES periodic={periodic} {name}: max abs diff {err:.3e} (E = {float(e0):.6f})")
        assert err < 1e-9


@pytest.mark.parametrize("periodic", [False, True])
def test_force_equals_minus_finite_difference_of_total_energy(periodic):
    model = _les_model()
    a = _atoms(seed=2, periodic=periodic, n=4)
    _, force, _ = _run(model, [a])
    worst, h = 0.0, 1e-5
    for i in range(len(a)):
        for c in range(3):
            plus, minus = a.copy(), a.copy()
            plus.positions[i, c] += h
            minus.positions[i, c] -= h
            fd = -(_run(model, [plus])[0] - _run(model, [minus])[0]) / (2 * h)
            worst = max(worst, abs(float(fd) - float(force[i, c])))
    print(f"L2 MACE-LES periodic={periodic}: max |F - F_fd| = {worst:.3e}, max |F| = {float(force.abs().max()):.3e}")
    assert worst < 1e-7 * max(1.0, float(force.abs().max()))


def test_stress_equals_finite_difference_strain_derivative_for_sr_and_les():
    model = _les_model()
    base = _base_from(model)
    a = _atoms(seed=4, periodic=True, n=5)
    volume = abs(np.linalg.det(CELL))
    h = 1e-5
    fd = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            eps = np.zeros((3, 3))
            eps[i, j] = eps[j, i] = 0.5 if i != j else 1.0
            energies = []
            for s in (+h, -h):
                b = a.copy()
                b.set_cell(a.cell.array @ (np.eye(3) + s * eps), scale_atoms=True)
                energies.append(float(_run(model, [b])[0]))
            fd[i, j] = (energies[0] - energies[1]) / (2 * h) / volume
    stress = _run(model, [a], compute_stress=True)[2]["stress"].detach()[0].numpy()
    sr_energies = lambda s: float(_run(base, [_strained(a, s)])[0])  # noqa: E731
    sr_fd = (sr_energies(+h) - sr_energies(-h)) / (2 * h) / volume
    sr_stress = _run(base, [a], compute_stress=True)[2]["stress"].detach()[0].numpy()
    sign = -1.0 if abs(np.trace(sr_stress) + sr_fd) < abs(np.trace(sr_stress) - sr_fd) else 1.0
    err = np.abs(stress - sign * fd).max()
    print(f"stress: sign convention {sign:+.0f} (from SR), max |stress - sign * dE/d eps / V| = {err:.3e}, max |stress| = {np.abs(stress).max():.3e}")
    assert err < 1e-7 * max(1e-3, np.abs(stress).max())


def _strained(atoms, s):
    b = atoms.copy()
    b.set_cell(atoms.cell.array @ (np.eye(3) + s * np.eye(3)), scale_atoms=True)
    return b


def test_gate_off_model_equals_base_model_bit_for_bit():
    model = _les_model()
    base = _base_from(model)
    frames = [_atoms(seed=s, periodic=bool(s % 2)) for s in range(4)]
    e_on = _run(model, frames)[0]
    model.les.enabled = False
    e_off, f_off, _ = _run(model, frames)
    e_base, f_base, _ = _run(base, frames)
    print(f"L5 MACE-LES: gate on vs off max abs diff {float((e_on - e_off).abs().max()):.3e}; gate off vs base equal: "
          f"{torch.equal(e_off, e_base) and torch.equal(f_off, f_base)}")
    assert float((e_on - e_off).abs().max()) > 1e-6
    assert torch.equal(e_off, e_base) and torch.equal(f_off, f_base)


def test_short_range_dimer_has_zero_force_beyond_receptive_field_and_les_does_not():
    model = _les_model()
    base = _base_from(model)
    dimer = Atoms(numbers=[8, 1], positions=[[0.0, 0.0, 0.0], [4 * R_MAX, 0.0, 0.0]], pbc=False)
    f_sr, f_lr = _run(base, [dimer])[1], _run(model, [dimer])[1]
    print(f"L6 MACE dimer at {4 * R_MAX} A (r_max {R_MAX}, 2 interactions): |F| SR = {float(f_sr.abs().max()):.3e}, LES = {float(f_lr.abs().max()):.3e}")
    assert torch.count_nonzero(f_sr) == 0
    assert float(f_lr.norm(dim=-1).min()) > 1e-8


@pytest.mark.parametrize("gate_on", [False, True])
def test_tiny_overfit_on_eight_frames_lowers_the_loss(gate_on):
    model = _les_model()
    model.les.enabled = gate_on
    frames = [_atoms(seed=s, n=4) for s in range(8)]
    batch_template = _batch(frames)
    g = torch.Generator().manual_seed(0)
    e_target = torch.randn(8, generator=g)
    f_target = torch.randn(32, 3, generator=g) * 0.5
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    losses = []
    for _ in range(40):
        batch = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch_template.items()}
        out = model(batch, training=True)
        loss = ((out["energy"] - e_target) ** 2).mean() + ((out["forces"] - f_target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    print(f"L10 MACE gate_on={gate_on}: loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    assert losses[-1] < 0.5 * losses[0]


def test_command_launches_the_les_entry_with_the_config_and_the_native_trainer_arguments():
    cmd = ml.build_command("D", "R", 3, LesConfig(sigma=1.5, hidden=(8, 4)), device="cpu", epochs=2)
    s = " ".join(cmd)
    assert cmd[1] == "-c" and "train_entry" in cmd[2] and "mace.cli.run_train" not in s
    assert "--les-json" in cmd and '"sigma": 1.5' in cmd[cmd.index("--les-json") + 1]
    assert "--name mace_les" in s and "--seed 3" in s and "--restart_latest" in cmd and "--model MACE" in s


def test_dry_run_and_noop_when_final_model_exists(tmp_path, capsys):
    assert ml.main(["--data-dir", "D", "--run-dir", str(tmp_path / "r"), "--dry-run", "--les-sigma", "2.0"]) == 0
    assert '"sigma": 2.0' in capsys.readouterr().out
    run = tmp_path / "done"
    run.mkdir()
    (run / "mace_les.model").write_bytes(b"x")
    assert ml.run("D", str(run), 0) == 0


def test_install_makes_the_native_builder_return_the_les_model(monkeypatch):
    monkeypatch.setattr(modules, "ScaleShiftMACE", modules.ScaleShiftMACE)
    ml.install(LesConfig(sigma=2.5, hidden=(5,)))
    torch.manual_seed(0)
    model = modules.ScaleShiftMACE(**_kwargs())
    assert isinstance(model, ml.ScaleShiftMACELES) and model.les.cfg.sigma == 2.5
    ml.install(LesConfig())


def test_native_trainer_trains_with_the_les_model_and_calculator_evaluates(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", SRC)
    from baselines.evaluation.evaluate import evaluate_file

    g = np.random.default_rng(0)
    d = tmp_path / "data"
    for name, n in (("train", 8), ("val", 3), ("test", 3)):
        rows = [{"atomic_numbers": [8, 1, 1], "positions": g.normal(scale=0.8, size=(3, 3)), "energy": float(-10 + g.normal()),
                 "forces": g.normal(size=(3, 3))} for _ in range(n)]
        write_extxyz(str(d / f"{name}.xyz"), rows)
    run = str(tmp_path / "run")
    rc = ml.run(str(d), run, 0, device="cpu", epochs=2, batch_size=4, r_max=3.0, num_channels=8, max_l=1, num_interactions=2, dtype="float64",
                ema=False, les_config=LesConfig(hidden=(8, 4)))
    assert rc == 0 and os.path.exists(ml.final_model_path(run))
    model = torch.load(ml.final_model_path(run), map_location="cpu", weights_only=False)
    assert isinstance(model, ml.ScaleShiftMACELES)
    m = evaluate_file(ml.load_calculator(ml.final_model_path(run)), os.path.join(d, "test.xyz"), os.path.join(run, "metrics.json"))
    assert m["n_structures"] == 3 and np.isfinite(m["energy_mae_meV"]) and np.isfinite(m["force_mae_meV_per_A"])
