"""L1, L2, L5, L6, L10 for the MACE plus reciprocal-space attention glue, and a tiny native-trainer run."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mace")
ase = pytest.importorskip("ase")

from ase import Atoms  # noqa: E402
from e3nn import o3  # noqa: E402
from mace import data as mdata, modules, tools  # noqa: E402
from mace.tools import torch_geometric  # noqa: E402

from baselines.longrange.addons.rsa import RSAConfig  # noqa: E402
from baselines.trainers import mace_rsa as mr  # noqa: E402

torch.set_default_dtype(torch.float64)
ZS = [1, 6, 8]
R_MAX = 3.0
CFG = RSAConfig(hidden=8, k_cutoff=1.0, n_rbf=4, spectral_hidden=8, box_min=12.0, box_pad=6.0)
TOL = 1e-12


def _config():
    return dict(
        r_max=R_MAX, num_bessel=4, num_polynomial_cutoff=5, max_ell=2, num_interactions=2, num_elements=len(ZS),
        interaction_cls=modules.interaction_classes["RealAgnosticResidualInteractionBlock"],
        interaction_cls_first=modules.interaction_classes["RealAgnosticInteractionBlock"], hidden_irreps=o3.Irreps("8x0e+8x1o"),
        MLP_irreps=o3.Irreps("8x0e"), atomic_energies=np.zeros((1, len(ZS))), avg_num_neighbors=6.0, atomic_numbers=ZS, correlation=2,
        gate=torch.nn.functional.silu, atomic_inter_scale=1.0, atomic_inter_shift=0.0,
    )


def _models(seed=0):
    torch.manual_seed(seed)
    base = modules.ScaleShiftMACE(**_config())
    cls = mr.model_class()
    torch.manual_seed(seed + 1)
    rsa = cls(**_config(), rsa=CFG)
    missing, unexpected = rsa.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("rsa_layers.") for k in missing)
    return base, rsa


def _batch(atoms_list):
    table = tools.AtomicNumberTable(ZS)
    items = [mdata.AtomicData.from_config(mdata.config_from_atoms(a), z_table=table, cutoff=R_MAX) for a in atoms_list]
    return next(iter(torch_geometric.dataloader.DataLoader(items, batch_size=len(items), shuffle=False))).to_dict()


def run(model, atoms_list, train=False):
    return model(_batch(atoms_list), training=train, compute_force=True)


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
    b = a.copy()
    pos = b.get_positions()
    if lattice is not None:
        pos = pos + lattice @ np.asarray(a.get_cell())
    if rot is not None:
        pos, b.cell = pos @ rot.T, np.asarray(a.get_cell()) @ rot.T
    if shift is not None:
        pos = pos + shift
    nums = b.get_atomic_numbers()
    if perm is not None:
        pos, nums = pos[perm], nums[perm]
    out = Atoms(numbers=nums, positions=pos, cell=b.get_cell(), pbc=b.get_pbc())
    return out


def test_gate_off_equals_the_base_model_bit_for_bit_and_gate_on_differs():
    base, rsa = _models()
    atoms = [_periodic(), _molecule()]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # multi-threaded CPU reductions are not bit-reproducible even for the base model
    try:
        run(base, atoms), run(rsa, atoms)  # the first call of a model differs from later ones in the last bit, base model included
        ref, ref2 = run(base, atoms), run(base, atoms)
        assert torch.equal(ref["forces"], ref2["forces"])
        rsa.set_gate(False)
        off = run(rsa, atoms)
    finally:
        torch.set_num_threads(threads)
    equal = torch.equal(ref["energy"], off["energy"]) and torch.equal(ref["forces"], off["forces"])
    print("L5 gate off: energy equal", torch.equal(ref["energy"], off["energy"]), " forces equal", torch.equal(ref["forces"], off["forces"]))
    assert equal
    rsa.set_gate(True)
    on = run(rsa, atoms)
    print("gate on vs base, max energy difference:", float((on["energy"] - ref["energy"]).abs().max()))
    assert (on["energy"] - ref["energy"]).abs().max() > 1e-6


def test_energy_invariances_on_periodic_and_molecular_graphs():
    _, rsa = _models()
    base_atoms = [_periodic(), _molecule()]
    e0 = run(rsa, base_atoms)["energy"].detach()
    rot, shift = _rot(), np.array([1.3, -0.7, 2.1])
    perms = [np.random.default_rng(3).permutation(len(a)) for a in base_atoms]
    lat = np.array([[1, -2, 0, 0, 0, 0]], dtype=float)
    cases = {
        "rotation": [_transform(a, rot=rot) for a in base_atoms],
        "translation": [_transform(a, shift=shift) for a in base_atoms],
        "permutation": [_transform(a, perm=p) for a, p in zip(base_atoms, perms)],
        "lattice_shift": [_transform(base_atoms[0], lattice=np.array([[1, -2, 1]] * 6, dtype=float)), base_atoms[1]],
    }
    errs = {k: float((run(rsa, v)["energy"].detach() - e0).abs().max() / max(1.0, float(e0.abs().max()))) for k, v in cases.items()}
    print("L1 model energy errors:", {k: f"{v:.2e}" for k, v in errs.items()})
    assert max(errs.values()) < TOL, errs


@pytest.mark.parametrize("make", [_periodic, _molecule])
def test_force_is_minus_the_finite_difference_energy_gradient(make):
    _, rsa = _models()
    atoms = make()
    forces = run(rsa, [atoms])["forces"].detach().numpy()
    h, fd = 1e-5, np.zeros_like(forces)
    for i in range(3):
        for c in range(3):
            e = []
            for sgn in (1, -1):
                a = atoms.copy()
                pos = a.get_positions()
                pos[i, c] += sgn * h
                a.set_positions(pos)
                e.append(float(run(rsa, [a])["energy"].detach()[0]))
            fd[i, c] = -(e[0] - e[1]) / (2 * h)
    err = np.abs(forces[:3] - fd[:3]).max() / max(1.0, np.abs(fd[:3]).max())
    print(f"L2 {make.__name__}: max |force - (-dE/dx)| relative {err:.2e}, force scale {np.abs(fd).max():.3e}")
    assert err < 1e-7


def test_dimer_beyond_the_receptive_field_has_zero_force_only_without_the_add_on():
    base, rsa = _models()
    dimer = Atoms(numbers=[8, 1], positions=[[0, 0, 0], [0, 0, 1.2 * R_MAX]])
    f_base = run(base, [dimer])["forces"].detach()
    f_rsa = run(rsa, [dimer])["forces"].detach()
    print("L6 dimer at", 1.2 * R_MAX, "A, r_max", R_MAX, ": short-range max |F| =", float(f_base.abs().max()), " RSA max |F| =", float(f_rsa.abs().max()))
    assert torch.count_nonzero(f_base) == 0 and f_rsa.abs().max() > 1e-8


def test_tiny_overfit_on_eight_frames_lowers_the_loss():
    _, rsa = _models()
    g = np.random.default_rng(7)
    frames = [Atoms(numbers=[6, 8, 1, 1, 1], positions=g.normal(scale=1.0, size=(5, 3))) for _ in range(8)]
    target_e = torch.tensor(g.normal(size=8))
    opt = torch.optim.Adam(rsa.parameters(), lr=5e-3)
    losses = []
    for _ in range(60):
        opt.zero_grad()
        out = run(rsa, frames, train=True)
        loss = ((out["energy"] - target_e) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    print("L10 MACE+RSA loss, step 0:", losses[0], " step 30:", losses[30], " step 59:", losses[-1])
    assert losses[-1] < 0.3 * losses[0]


def test_pbc_is_recovered_from_the_synthetic_vacuum_vectors():
    atoms = [_periodic(), _molecule(), Atoms(numbers=[8, 1], positions=[[0, 0, 0], [0, 0, 1.0]], cell=[6.0, 6.0, 0.0], pbc=[True, True, False])]
    batch = _batch(atoms)
    pbc = mr.infer_pbc(batch["cell"].reshape(-1, 3, 3), batch["positions"], batch["batch"], R_MAX)
    assert pbc.tolist() == [[True] * 3, [False] * 3, [True, True, False]]


def test_rsa_layers_receive_gradients():
    _, rsa = _models()
    out = run(rsa, [_periodic(), _molecule()], train=True)
    out["energy"].sum().backward()
    grads = [p.grad is not None and float(p.grad.abs().sum()) > 0 for n, p in rsa.rsa_layers.named_parameters() if "charge_value" not in n]
    print("rsa parameters with gradient:", sum(grads), "of", len(grads))
    assert all(grads)


def test_command_selects_the_worker_and_carries_the_rsa_config():
    cmd = mr.build_command("D", "R", 3, rsa=CFG, device="cpu")
    assert cmd[1:4] == ["-m", "baselines.trainers.mace_rsa", "--worker"] and "mace.cli.run_train" not in cmd
    assert json.loads(cmd[cmd.index("--rsa-json") + 1])["k_cutoff"] == CFG.k_cutoff
    assert "--name" in cmd and cmd[cmd.index("--name") + 1] == "mace_rsa" and "--train_file" in cmd


def test_run_is_a_noop_once_the_final_model_exists(tmp_path):
    (tmp_path / "mace_rsa.model").write_bytes(b"x")
    assert mr.run("D", str(tmp_path), 0) == 0


def test_native_trainer_trains_saves_and_the_calculator_evaluates(tmp_path):
    from baselines.evaluation.evaluate import evaluate_file
    from baselines.export.extxyz import write_extxyz

    g = np.random.default_rng(0)
    d = tmp_path / "data"
    for name, n in (("train", 8), ("val", 3), ("test", 3)):
        rows = [{"atomic_numbers": [8, 1, 1], "positions": g.normal(scale=0.8, size=(3, 3)), "energy": float(-10 + g.normal()),
                 "forces": g.normal(size=(3, 3))} for _ in range(n)]
        write_extxyz(str(d / f"{name}.xyz"), rows)
    run_dir = str(tmp_path / "run")
    rc = mr.run(str(d), run_dir, 0, rsa=CFG, device="cpu", epochs=2, batch_size=4, r_max=3.0, num_channels=8, max_l=1, num_interactions=2,
                dtype="float64", ema=False)
    assert rc == 0 and os.path.exists(mr.final_model_path(run_dir))
    m = evaluate_file(mr.load_calculator(mr.final_model_path(run_dir)), os.path.join(str(d), "test.xyz"), os.path.join(run_dir, "metrics.json"))
    print("trained and evaluated:", {k: m[k] for k in ("n_structures", "energy_mae_meV", "force_mae_meV_per_A")})
    assert m["n_structures"] == 3 and np.isfinite(m["energy_mae_meV"]) and np.isfinite(m["force_mae_meV_per_A"])
