"""PaiNN + LES glue: L1 invariances, L2 forces, L5 gate, L6 reach, L10 overfit, and the SchNetPack experiment wiring."""
from __future__ import annotations

import copy
import os

import numpy as np
import pytest

pytest.importorskip("ase")
from baselines.trainers.spk_launch import ensure_schnetpack_importable  # noqa: E402

ensure_schnetpack_importable()
torch = pytest.importorskip("torch")
spk = pytest.importorskip("schnetpack")

import baselines  # noqa: E402
from ase import Atoms  # noqa: E402
from baselines.longrange.addons.les import LesConfig  # noqa: E402
from baselines.tests.test_nequip_wrapper import _export  # noqa: E402
from baselines.trainers import painn_les as pl  # noqa: E402

SRC = os.path.dirname(os.path.dirname(os.path.abspath(baselines.__file__)))
CUTOFF = 3.0
TINY = {"model.representation.n_atom_basis": 8, "model.representation.n_interactions": 1, "model.representation.radial_basis.n_rbf": 6}
CELL = np.array([[7.0, 0.0, 0.0], [1.0, 6.5, 0.0], [0.5, 0.8, 7.5]])  # lattice vectors as rows (ASE)


def _nnp(les_mode="les", les=None, seed=0):
    torch.manual_seed(seed)
    rep = spk.representation.PaiNN(
        n_atom_basis=12, n_interactions=2, radial_basis=spk.nn.GaussianRBF(n_rbf=6, cutoff=CUTOFF), cutoff_fn=spk.nn.CosineCutoff(CUTOFF)
    )
    modules = [spk.atomistic.Atomwise(n_in=12, output_key="energy"), spk.atomistic.Forces(energy_key="energy", force_key="forces")]
    model = pl.build_les_nnp(
        les=les, les_mode=les_mode, representation=rep, input_modules=[spk.atomistic.PairwiseDistances()], output_modules=modules
    )
    return model.double()


def _converter():
    return spk.interfaces.AtomsConverter(neighbor_list=spk.transform.ASENeighborList(cutoff=CUTOFF), dtype=torch.float64)


def _atoms(seed=0, periodic=False, n=5):
    g = np.random.default_rng(seed)
    pos = g.uniform(0.0, 4.0, size=(n, 3))
    a = Atoms(numbers=g.choice([1, 6, 8], size=n), positions=pos, cell=CELL if periodic else None, pbc=periodic)
    return a


def _predict(model, atoms_list):
    batch = _converter()(atoms_list)
    out = model(batch)
    return out["energy"].detach().reshape(-1), out["forces"].detach()


def _les_model(seed=0):
    # a larger output scale makes the long-range term clearly visible against numerical noise
    return _nnp(les={"output_scale": 1.0}, seed=seed)


@pytest.mark.parametrize("periodic", [False, True])
def test_energy_invariant_to_rotation_translation_permutation_and_lattice_shift(periodic):
    model = _les_model()
    a = _atoms(periodic=periodic)
    e0, f0 = _predict(model, a)
    rng = np.random.default_rng(3)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    rotated = Atoms(numbers=a.numbers, positions=a.positions @ q.T, cell=a.cell.array @ q.T if periodic else None, pbc=periodic)
    translated = Atoms(numbers=a.numbers, positions=a.positions + [0.4, -1.1, 2.3], cell=a.cell if periodic else None, pbc=periodic)
    perm = rng.permutation(len(a))
    permuted = Atoms(numbers=a.numbers[perm], positions=a.positions[perm], cell=a.cell if periodic else None, pbc=periodic)
    cases = {"rotation": rotated, "translation": translated, "permutation": permuted}
    if periodic:
        shifted = a.copy()
        shifted.positions[1] += CELL.T @ np.array([1.0, -1.0, 1.0])
        cases["lattice shift"] = shifted
    for name, other in cases.items():
        e1, _ = _predict(model, other)
        err = float((e1 - e0).abs().max())
        print(f"L1 PaiNN-LES periodic={periodic} {name}: max abs diff {err:.3e} (E = {float(e0):.6f})")
        assert err < 1e-9


@pytest.mark.parametrize("periodic", [False, True])
def test_force_equals_minus_finite_difference_of_total_energy(periodic):
    model = _les_model()
    a = _atoms(seed=2, periodic=periodic, n=4)
    _, force = _predict(model, a)
    worst, h = 0.0, 1e-5
    for i in range(len(a)):
        for c in range(3):
            plus, minus = a.copy(), a.copy()
            plus.positions[i, c] += h
            minus.positions[i, c] -= h
            fd = -(_predict(model, plus)[0] - _predict(model, minus)[0]) / (2 * h)
            worst = max(worst, abs(float(fd) - float(force[i, c])))
    print(f"L2 PaiNN-LES periodic={periodic}: max |F - F_fd| = {worst:.3e}, max |F| = {float(force.abs().max()):.3e}")
    assert worst < 1e-7 * max(1.0, float(force.abs().max()))


def test_gate_off_model_equals_base_model_bit_for_bit():
    les = _les_model()
    base = pl.build_les_nnp(les_mode="none", representation=les.representation, input_modules=list(les.input_modules),
                            output_modules=[m for m in les.output_modules if not isinstance(m, pl.LesOutput)])
    les_output = next(m for m in les.output_modules if isinstance(m, pl.LesOutput))
    atoms = [_atoms(seed=s, periodic=bool(s % 2)) for s in range(4)]
    e_on, _ = _predict(les, atoms)
    les_output.addon.enabled = False
    e_off, f_off = _predict(les, atoms)
    e_base, f_base = _predict(base, atoms)
    print(f"L5 PaiNN-LES: gate on vs off max abs diff {float((e_on - e_off).abs().max()):.3e}; gate off vs base equal: "
          f"{torch.equal(e_off, e_base) and torch.equal(f_off, f_base)}")
    assert float((e_on - e_off).abs().max()) > 1e-6
    assert torch.equal(e_off, e_base) and torch.equal(f_off, f_base)


def test_short_range_dimer_has_zero_force_beyond_receptive_field_and_les_does_not():
    les = _les_model()
    base = pl.build_les_nnp(les_mode="none", representation=les.representation, input_modules=list(les.input_modules),
                            output_modules=[m for m in les.output_modules if not isinstance(m, pl.LesOutput)])
    dimer = Atoms(numbers=[8, 1], positions=[[0.0, 0.0, 0.0], [4 * CUTOFF, 0.0, 0.0]], pbc=False)
    _, f_sr = _predict(base, dimer)
    _, f_lr = _predict(les, dimer)
    print(f"L6 PaiNN dimer at {4 * CUTOFF} A (cutoff {CUTOFF}, 2 interactions): |F| SR = {float(f_sr.abs().max()):.3e}, LES = {float(f_lr.abs().max()):.3e}")
    assert torch.count_nonzero(f_sr) == 0
    assert float(f_lr.norm(dim=-1).min()) > 1e-8


@pytest.mark.parametrize("les_mode", ["none", "les"])
def test_tiny_overfit_on_eight_frames_lowers_the_loss(les_mode):
    model = _nnp(les_mode=les_mode, les={"output_scale": 1.0})
    model.train()
    frames = [_atoms(seed=s, n=4) for s in range(8)]
    g = torch.Generator().manual_seed(0)
    e_target = torch.randn(8, dtype=torch.float64, generator=g)
    f_target = torch.randn(32, 3, dtype=torch.float64, generator=g) * 0.5
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    losses = []
    for _ in range(60):
        out = model(_converter()(frames))
        loss = ((out["energy"].reshape(-1) - e_target) ** 2).mean() + ((out["forces"] - f_target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    print(f"L10 PaiNN les_mode={les_mode}: loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    assert losses[-1] < 0.5 * losses[0]


def test_les_parameters_exist_only_when_the_mode_is_les():
    names = lambda m: [n for n, _ in m.named_parameters() if "addon" in n]  # noqa: E731
    assert names(_nnp(les_mode="none")) == []
    assert any("charges" in n for n in names(_nnp()))


def test_wrapper_experiment_selects_the_les_target(tmp_path, monkeypatch, capsys):
    data = _export(tmp_path, monkeypatch)
    run = str(tmp_path / "run")
    cfg = LesConfig(sigma=1.5, dl=3.0, hidden=(8, 4))
    assert pl.run(data, run, 0, dry_run=True, les_mode="les", les_config=cfg, device="cpu", cutoff=3.0, overrides=TINY) == 0
    import yaml

    with open(os.path.join(run, "spk_configs", "experiment", "baseline.yaml")) as f:
        exp = yaml.safe_load(f)
    assert exp["model"]["_target_"] == pl.LES_MODEL_TARGET and exp["model"]["les_mode"] == "les"
    assert exp["model"]["les"]["sigma"] == 1.5 and exp["model"]["les"]["hidden"] == [8, 4]
    assert "model/representation=painn" in capsys.readouterr().out


def test_native_trainer_trains_with_the_les_model_and_calculator_evaluates(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", SRC)
    from baselines.evaluation.evaluate import evaluate_file

    data, run = _export(tmp_path, monkeypatch), str(tmp_path / "run")
    rc = pl.run(data, run, 0, device="cpu", epochs=2, batch_size=3, cutoff=3.0, overrides=TINY, les_config=LesConfig(hidden=(8, 4)))
    assert rc == 0
    m = evaluate_file(pl.load_calculator(run), os.path.join(data, "test.xyz"), os.path.join(run, "metrics.json"))
    assert m["n_structures"] == 3 and np.isfinite(m["energy_mae_meV"]) and np.isfinite(m["force_mae_meV_per_A"])
    model = torch.load(os.path.join(run, "spk", "best_model"), map_location="cpu", weights_only=False)
    assert any(isinstance(mod, pl.LesOutput) for mod in model.output_modules)
