"""L1, L2, L5, L6, L10 for the PaiNN plus reciprocal-space attention glue, and a tiny native-trainer run."""
from __future__ import annotations

import contextlib
import dataclasses
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ase")
pytest.importorskip("yaml")

from baselines.trainers.spk_launch import ensure_schnetpack_importable  # noqa: E402

ensure_schnetpack_importable()
spk = pytest.importorskip("schnetpack")

from ase import Atoms  # noqa: E402

from baselines.longrange.addons.rsa import RSAConfig  # noqa: E402
from baselines.tests.test_nequip_wrapper import _export  # noqa: E402
from baselines.trainers import painn_rsa as pr  # noqa: E402
from baselines.trainers import schnetpack_wrapper as sw  # noqa: E402

CUTOFF = 3.0
N_BASIS = 8
CFG = RSAConfig(hidden=8, k_cutoff=1.0, n_rbf=4, spectral_hidden=8, box_min=12.0, box_pad=6.0)
TOL = 1e-12
TINY = {"model.representation.n_atom_basis": 8, "model.representation.n_interactions": 2, "model.representation.radial_basis.n_rbf": 6}


@contextlib.contextmanager
def f64():
    # SchNetPack builds float32 buffers, so models are built in float32, converted with .double(), and run under a float64 default (PaiNN allocates mu at the default dtype)
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(torch.float32)


def _parts(seed=0):
    torch.manual_seed(seed)
    rep = spk.representation.PaiNN(
        n_atom_basis=N_BASIS, n_interactions=2, radial_basis=spk.nn.GaussianRBF(n_rbf=6, cutoff=CUTOFF), cutoff_fn=spk.nn.CosineCutoff(CUTOFF),
    )
    return dict(
        representation=rep, input_modules=[spk.atomistic.PairwiseDistances()],
        output_modules=[spk.atomistic.Atomwise(n_in=N_BASIS, output_key="energy", aggregation_mode="sum"),
                        spk.atomistic.Forces(energy_key="energy", force_key="forces")],
        postprocessors=[], do_postprocessing=False, input_dtype_str="float64",
    )


def _models(charge_mode="none"):
    base = spk.model.NeuralNetworkPotential(**_parts(0)).double()
    parts = _parts(0)
    torch.manual_seed(5)
    return base, pr.build_rsa_nnp(rsa=dataclasses.asdict(CFG), charge_mode=charge_mode, **parts).double()


def run(model, atoms_list):
    conv = spk.interfaces.AtomsConverter(neighbor_list=spk.transform.MatScipyNeighborList(cutoff=CUTOFF), dtype=torch.float64, device="cpu")
    with f64():
        out = model(conv(atoms_list))
    return out["energy"].detach().reshape(-1), out["forces"].detach()


def _periodic(seed=0):
    g = np.random.default_rng(seed)
    cell = np.array([[8.0, 0.5, 0.0], [0.0, 8.5, 0.4], [0.3, 0.0, 9.0]])
    return Atoms(numbers=[1, 6, 8, 1, 6, 8], positions=g.uniform(0, 8, (6, 3)), cell=cell, pbc=True)


def _molecule(seed=1):
    g = np.random.default_rng(seed)
    return Atoms(numbers=[6, 8, 1, 1, 1], positions=g.normal(scale=1.0, size=(5, 3)))


def _rot(seed=1):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else q * np.array([-1, 1, 1])


def _transform(a, rot=None, shift=None, perm=None, lattice=None):
    pos, cell = a.get_positions(), np.asarray(a.get_cell())
    if lattice is not None:
        pos = pos + lattice @ cell
    if rot is not None:
        pos, cell = pos @ rot.T, cell @ rot.T
    if shift is not None:
        pos = pos + shift
    nums = a.get_atomic_numbers()
    if perm is not None:
        pos, nums = pos[perm], nums[perm]
    return Atoms(numbers=nums, positions=pos, cell=cell, pbc=a.get_pbc())


def test_gate_off_equals_the_base_model_bit_for_bit_and_gate_on_differs():
    base, rsa = _models()
    atoms = [_periodic(), _molecule()]
    (e0, f0), (e1, f1) = run(base, atoms), run(rsa, atoms)
    assert not torch.equal(e0, e1)
    rsa.representation.set_gate(False)
    e2, f2 = run(rsa, atoms)
    print("L5 gate off: energy equal", torch.equal(e0, e2), " forces equal", torch.equal(f0, f2), "; gate on max |dE|", float((e1 - e0).abs().max()))
    assert torch.equal(e0, e2) and torch.equal(f0, f2)


def test_energy_invariances_on_periodic_and_molecular_graphs():
    _, rsa = _models()
    base_atoms = [_periodic(), _molecule()]
    e0, _ = run(rsa, base_atoms)
    perms = [np.random.default_rng(3).permutation(len(a)) for a in base_atoms]
    cases = {
        "rotation": [_transform(a, rot=_rot()) for a in base_atoms],
        "translation": [_transform(a, shift=np.array([1.3, -0.7, 2.1])) for a in base_atoms],
        "permutation": [_transform(a, perm=p) for a, p in zip(base_atoms, perms)],
        "lattice_shift": [_transform(base_atoms[0], lattice=np.array([[1, -2, 1]] * 6, dtype=float)), base_atoms[1]],
    }
    errs = {k: float((run(rsa, v)[0] - e0).abs().max() / max(1.0, float(e0.abs().max()))) for k, v in cases.items()}
    print("L1 model energy errors:", {k: f"{v:.2e}" for k, v in errs.items()})
    assert max(errs.values()) < TOL, errs


@pytest.mark.parametrize("make", [_periodic, _molecule])
def test_force_is_minus_the_finite_difference_energy_gradient(make):
    _, rsa = _models()
    atoms = make()
    forces = run(rsa, [atoms])[1].numpy()
    h, fd = 1e-5, np.zeros_like(forces)
    for i in range(3):
        for c in range(3):
            e = []
            for sgn in (1, -1):
                a = atoms.copy()
                pos = a.get_positions()
                pos[i, c] += sgn * h
                a.set_positions(pos)
                e.append(float(run(rsa, [a])[0][0]))
            fd[i, c] = -(e[0] - e[1]) / (2 * h)
    err = np.abs(forces[:3] - fd[:3]).max() / max(1.0, np.abs(fd[:3]).max())
    print(f"L2 {make.__name__}: max |force - (-dE/dx)| relative {err:.2e}, force scale {np.abs(fd).max():.3e}")
    assert err < 1e-7


def test_dimer_beyond_the_receptive_field_has_zero_force_only_without_the_add_on():
    base, rsa = _models()
    dimer = Atoms(numbers=[8, 1], positions=[[0, 0, 0], [0, 0, 1.2 * CUTOFF]])
    f_base, f_rsa = run(base, [dimer])[1], run(rsa, [dimer])[1]
    print("L6 dimer at", 1.2 * CUTOFF, "A, cutoff", CUTOFF, ": short-range max |F| =", float(f_base.abs().max()), " RSA max |F| =", float(f_rsa.abs().max()))
    assert torch.count_nonzero(f_base) == 0 and f_rsa.abs().max() > 1e-8


def test_tiny_overfit_on_eight_frames_lowers_the_loss():
    _, rsa = _models()
    g = np.random.default_rng(7)
    frames = [Atoms(numbers=[6, 8, 1, 1, 1], positions=g.normal(scale=1.0, size=(5, 3))) for _ in range(8)]
    target = torch.tensor(g.normal(size=8))
    conv = spk.interfaces.AtomsConverter(neighbor_list=spk.transform.MatScipyNeighborList(cutoff=CUTOFF), dtype=torch.float64, device="cpu")
    opt = torch.optim.Adam(rsa.parameters(), lr=5e-3)
    losses = []
    for _ in range(60):
        opt.zero_grad()
        with f64():
            loss = ((rsa(conv(frames))["energy"].reshape(-1) - target) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    print("L10 PaiNN+RSA loss, step 0:", losses[0], " step 30:", losses[30], " step 59:", losses[-1])
    assert losses[-1] < 0.3 * losses[0]


def test_charge_embedding_composes_with_the_add_on():
    _, rsa = _models("embed")
    conv = spk.interfaces.AtomsConverter(
        neighbor_list=spk.transform.MatScipyNeighborList(cutoff=CUTOFF), dtype=torch.float64, device="cpu",
        additional_inputs={"total_charge": torch.tensor([1.0])},
    )
    with f64():
        e = rsa(conv([_molecule(), _molecule(2)]))["energy"].detach()
    assert torch.isfinite(e).all()


def test_experiment_targets_the_factory_and_keeps_the_rsa_config():
    summary = {"db": "d.db", "split": "s.npz", "n_train": 1, "n_val": 1, "n_test": 1, "has_forces": True, "fixed_composition": True}
    exp = pr.build_experiment(summary, "R", 0, CFG)
    assert exp["model"]["_target_"] == pr.RSA_MODEL_TARGET and exp["model"]["rsa"] == dataclasses.asdict(CFG)
    assert exp["model"]["charge_mode"] == "none" and "total_charge" not in exp["data"]["property_units"]


def test_database_keeps_cell_and_pbc(tmp_path, monkeypatch):
    from baselines.export.extxyz import read_extxyz

    data = _export(tmp_path, monkeypatch)
    s = pr.build_database(data, str(tmp_path / "db"))
    got = spk.data.ASEAtomsData(s["db"]).conn.get(1).toatoms()
    assert s["n_train"] == 9 and got.get_pbc().tolist() == [False] * 3
    assert len(read_extxyz(os.path.join(data, "train.xyz"))) == 9


def test_native_trainer_trains_saves_and_the_calculator_evaluates(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(pr.__file__)))))
    from baselines.evaluation.evaluate import evaluate_file

    data, run_dir = _export(tmp_path, monkeypatch), str(tmp_path / "run")
    rc = pr.run(data, run_dir, 0, rsa=CFG, device="cpu", epochs=2, batch_size=3, cutoff=CUTOFF, overrides=TINY)
    assert rc == 0 and os.path.exists(sw.best_model_path(run_dir))
    m = evaluate_file(pr.load_calculator(run_dir), os.path.join(data, "test.xyz"), os.path.join(run_dir, "metrics.json"))
    print("trained and evaluated:", {k: m[k] for k in ("n_structures", "energy_mae_meV", "force_mae_meV_per_A")})
    assert m["n_structures"] == 3 and np.isfinite(m["energy_mae_meV"]) and np.isfinite(m["force_mae_meV_per_A"])
