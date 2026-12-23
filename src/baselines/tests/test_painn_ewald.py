"""L1, L2, L5, L6, L10 for PaiNN with Ewald message passing (SchNetPack) on tiny synthetic structures."""
from __future__ import annotations

import contextlib
import copy
import itertools
import json
import os
from dataclasses import asdict

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ase")
pytest.importorskip("yaml")

from baselines.longrange.addons.ewald_mp import EwaldMPConfig  # noqa: E402
from baselines.trainers import painn_ewald as pe  # noqa: E402
from baselines.trainers.spk_launch import ensure_schnetpack_importable  # noqa: E402

CUTOFF = 4.0
CFG = EwaldMPConfig(k_cutoff=1.2, n_rbf=6, n_shells=12)


@contextlib.contextmanager
def _float64():
    # PaiNN allocates its initial vector features in the default dtype
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def _spk():
    ensure_schnetpack_importable()
    return pytest.importorskip("schnetpack")


def _base(spk, seed=0):
    torch.manual_seed(seed)
    rep = spk.representation.PaiNN(
        n_atom_basis=12, n_interactions=2, radial_basis=spk.nn.GaussianRBF(n_rbf=8, cutoff=CUTOFF), cutoff_fn=spk.nn.CosineCutoff(CUTOFF)
    )
    return spk.model.NeuralNetworkPotential(
        representation=rep, input_modules=[spk.atomistic.PairwiseDistances()],
        output_modules=[spk.atomistic.Atomwise(n_in=12, output_key="energy", aggregation_mode="sum"),
                        spk.atomistic.Forces(energy_key="energy", force_key="forces")],
    ).double()


def _ewald(base, cfg=CFG):
    model = copy.deepcopy(base)
    model.representation = pe.EwaldConditioned(model.representation, cfg)
    return model.double()


def _converter(spk):
    return spk.interfaces.AtomsConverter(neighbor_list=spk.transform.ASENeighborList(cutoff=CUTOFF), dtype=torch.float64)


def _structures(seed=2):
    from ase import Atoms

    rng = np.random.default_rng(seed)
    cell = np.array([[4.9, 0.0, 0.0], [0.9, 4.6, 0.0], [0.3, 0.6, 5.2]])
    crystal = Atoms("Cu2O2", scaled_positions=rng.uniform(size=(4, 3)), cell=cell, pbc=True)
    molecule = Atoms("COHH", positions=rng.normal(size=(4, 3)) * 1.2)
    return [crystal, molecule]


def _run(model, conv, structures):
    with _float64():
        out = model(conv(structures))
    return out["energy"], out["forces"]


def test_gate_off_equals_base_model_bit_for_bit():
    spk = _spk()
    base, conv, atoms = _base(spk), _converter(spk), _structures()
    model = _ewald(base, EwaldMPConfig(**{**asdict(CFG), "enabled": False}))
    e0, f0 = _run(base, conv, atoms)
    e1, f1 = _run(model, conv, atoms)
    assert torch.equal(e0, e1) and torch.equal(f0, f1)
    model.representation.set_gate(True)
    assert not torch.equal(_run(model, conv, atoms)[0], e0)


def test_energy_is_invariant_to_rotation_translation_permutation_and_lattice_shift():
    spk = _spk()
    model, conv, atoms = _ewald(_base(spk)), _converter(spk), _structures()
    e, f = _run(model, conv, atoms)
    q, r = np.linalg.qr(np.random.default_rng(4).normal(size=(3, 3)))
    rot = q * np.sign(np.diag(r))
    rotated, shifted, permuted, relattice = (copy.deepcopy(atoms) for _ in range(4))
    for a in rotated:
        a.set_cell(a.cell.array @ rot.T)
        a.set_positions(a.positions @ rot.T)
    for a in shifted:
        a.translate([0.7, -1.9, 2.3])
    perm = [2, 0, 3, 1]
    for k, a in enumerate(permuted):
        permuted[k] = a[perm]
    crystal = relattice[0]
    cell = crystal.cell.array.copy()
    crystal.set_positions(crystal.positions + cell[1] - 2 * cell[2])
    cell[0] = cell[0] + cell[1]  # lattice vectors are rows in ASE
    crystal.set_cell(cell, scale_atoms=False)
    errs = {"rotation": (_run(model, conv, rotated)[0] - e).abs().max(), "translation": (_run(model, conv, shifted)[0] - e).abs().max(),
            "permutation": (_run(model, conv, permuted)[0] - e).abs().max(), "lattice shift": (_run(model, conv, relattice)[0] - e).abs().max()}
    print({k: f"{v.item():.2e}" for k, v in errs.items()})
    assert all(v < 1e-9 for v in errs.values())
    f_rot = _run(model, conv, rotated)[1]
    assert (f_rot - torch.cat([f[:4], f[4:]]) @ torch.tensor(rot.T)).abs().max() < 1e-9


def test_force_equals_minus_finite_difference_energy_gradient():
    spk = _spk()
    model, conv, atoms = _ewald(_base(spk)), _converter(spk), _structures()
    _, forces = _run(model, conv, atoms)
    eps, worst = 1e-5, 0.0
    for graph, atom, c in itertools.product(range(2), range(4), range(3)):
        e = []
        for sign in (1, -1):
            moved = copy.deepcopy(atoms)
            pos = moved[graph].positions.copy()
            pos[atom, c] += sign * eps
            moved[graph].set_positions(pos)
            e.append(_run(model, conv, moved)[0][graph].item())
        worst = max(worst, abs(-(e[0] - e[1]) / (2 * eps) - forces[graph * 4 + atom, c].item()))
    print(f"L2 max abs error force vs -dE/dx: {worst:.3e} (max |F| {forces.abs().max().item():.3e})")
    assert worst < 1e-7


def test_dimer_beyond_receptive_field_has_zero_force_only_without_ewald():
    from ase import Atoms

    spk = _spk()
    base, conv = _base(spk), _converter(spk)
    model = _ewald(base)
    dimer = Atoms("OO", positions=[[0, 0, 0], [0, 0, 30.0]])  # receptive field is 2 x CUTOFF = 8 A
    f_short = _run(base, conv, [dimer])[1]
    f_long = _run(model, conv, [dimer])[1]
    print(f"L6 dimer force at 30 A: short-range {f_short.abs().max().item():.3e}, Ewald-MP {f_long.abs().max().item():.3e}")
    assert torch.count_nonzero(f_short) == 0 and f_long.abs().max() > 1e-8


def test_experiment_names_the_model_target_and_the_gate(tmp_path, monkeypatch):
    _spk()
    from baselines.tests.test_nequip_wrapper import _export

    data, run = _export(tmp_path, monkeypatch), str(tmp_path / "run")
    assert pe.main(["--data-dir", data, "--run-dir", run, "--ewald-gate", "off", "--ewald-n-rbf", "7", "--dry-run"]) == 0
    import yaml

    with open(os.path.join(run, "spk_configs", "experiment", "baseline.yaml")) as f:
        exp = yaml.safe_load(f)
    assert exp["model"]["_target_"] == pe.MODEL_TARGET and exp["model"]["ewald"]["enabled"] is False and exp["model"]["ewald"]["n_rbf"] == 7
    with open(os.path.join(run, "wrapper.json")) as f:
        assert json.load(f)["model"] == "painn"


def test_tiny_overfit_of_eight_frames_lowers_the_loss():
    spk = _spk()
    rng = np.random.default_rng(0)
    from ase import Atoms

    frames = [Atoms("CHHO", positions=rng.normal(size=(4, 3)) * 1.1) for _ in range(8)]
    e_t = torch.tensor(rng.normal(size=8))
    f_t = torch.tensor(rng.normal(size=(32, 3)) * 0.5)
    model = _ewald(_base(spk))
    batch_in = _converter(spk)(frames)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(80):
        opt.zero_grad()
        with _float64():
            out = model({k: v.clone() for k, v in batch_in.items()})
        loss = ((out["energy"] - e_t) ** 2).mean() + ((out["forces"] - f_t) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    print(f"L10 PaiNN-Ewald overfit loss: step 0 {losses[0]:.4f}, step 20 {losses[20]:.4f}, step 79 {losses[-1]:.4f}")
    assert losses[-1] < 0.5 * losses[0]


def test_native_trainer_runs_with_ewald_and_the_calculator_loads(tmp_path, monkeypatch):
    _spk()
    from baselines.evaluation.evaluate import evaluate_file
    from baselines.tests.test_nequip_wrapper import _export
    from baselines.tests.test_schnetpack_wrapper import SRC, TINY
    from baselines.trainers import schnetpack_wrapper as sw

    monkeypatch.setenv("PYTHONPATH", SRC)
    data, run = _export(tmp_path, monkeypatch), str(tmp_path / "run")
    rc = pe.run(data, run, 0, ewald=CFG, device="cpu", epochs=2, batch_size=3, cutoff=3.0, overrides=TINY)
    assert rc == 0 and os.path.exists(sw.best_model_path(run))
    m = evaluate_file(pe.load_calculator(run), os.path.join(data, "test.xyz"))
    assert np.isfinite(m["energy_mae_meV"])
