"""L7: charge embedding separates Ag3+ from Ag3-, is deterministic per charge, and vanishes at charge 0."""
from __future__ import annotations

import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from baselines.longrange.addons.charge_embed import ChargeConditioned, ChargeEmbedding  # noqa: E402
from baselines.trainers import schnetpack_wrapper as sw  # noqa: E402

N_FEATURES = 8


def _graph(n_graphs=2):
    z = torch.tensor([47, 47, 47] * n_graphs)
    return z, torch.arange(n_graphs).repeat_interleave(3)


def _embed():
    torch.manual_seed(0)
    return ChargeEmbedding(100, N_FEATURES)


def test_opposite_charges_give_different_embeddings_and_equal_charges_identical_ones():
    emb, (z, g) = _embed(), _graph()
    plus, minus = emb(z, g, torch.tensor([1.0, 1.0])), emb(z, g, torch.tensor([-1.0, -1.0]))
    assert (plus - minus).abs().max() > 1e-3
    assert torch.equal(plus[:3], plus[3:])
    assert torch.equal(emb(z, g, torch.tensor([1.0, -1.0]))[:3], plus[:3])


def test_charge_zero_is_exactly_no_embedding():
    emb, (z, g) = _embed(), _graph()
    assert torch.count_nonzero(emb(z, g, torch.zeros(2))) == 0


def test_total_embedded_charge_is_linear_in_q_per_graph():
    emb, (z, g) = _embed(), _graph(1)
    one = emb(z, g, torch.tensor([1.0]))
    assert torch.allclose(emb(z, g, torch.tensor([3.0])), 3 * one, atol=1e-6, rtol=0)


def test_permuting_atoms_permutes_the_embedding():
    emb = _embed()
    z, g = torch.tensor([47, 29, 8]), torch.zeros(3, dtype=torch.long)
    perm = torch.tensor([2, 0, 1])
    q = torch.tensor([1.0])
    assert torch.allclose(emb(z, g, q)[perm], emb(z[perm], g, q), atol=1e-7, rtol=0)


def test_softmax_is_stable_for_large_logits():
    emb, (z, g) = _embed(), _graph(1)
    with torch.no_grad():
        emb.logit.weight.fill_(1e4)
    assert torch.isfinite(emb(z, g, torch.tensor([1.0]))).all()


def test_experiment_switch_only_changes_the_model_target_and_units():
    summary = {"db": "d.db", "split": "s.npz", "n_train": 1, "n_val": 1, "n_test": 1, "has_forces": True, "fixed_composition": True}
    plain = sw.build_experiment(summary, "R", 0)
    charged = sw.build_experiment({**summary, "charge": "embed"}, "R", 0)
    assert "_target_" not in plain["model"] and "total_charge" not in plain["data"]["property_units"]
    assert charged["model"]["_target_"] == sw.CHARGED_MODEL_TARGET
    assert charged["data"]["property_units"]["total_charge"] == sw.CHARGE_UNIT
    assert {k: v for k, v in charged["model"].items() if k != "_target_"} == plain["model"]


def _spk():
    from baselines.trainers.spk_launch import ensure_schnetpack_importable

    ensure_schnetpack_importable()
    return pytest.importorskip("schnetpack")


def _nnp(spk, kind, charge_mode, seed=0):
    from baselines.longrange.addons.charge_embed import build_charged_nnp

    cutoff = 5.0
    torch.manual_seed(seed)
    kw = dict(n_atom_basis=16, radial_basis=spk.nn.GaussianRBF(n_rbf=8, cutoff=cutoff), cutoff_fn=spk.nn.CosineCutoff(cutoff))
    rep = spk.representation.SchNet(n_interactions=2, **kw) if kind == "schnet" else spk.representation.PaiNN(n_interactions=2, **kw)
    return build_charged_nnp(
        charge_mode=charge_mode, representation=rep, input_modules=[spk.atomistic.PairwiseDistances()],
        output_modules=[spk.atomistic.Atomwise(n_in=16, output_key="energy", aggregation_mode="sum")],
    )


def _ag3(charge):
    from ase import Atoms

    atoms = Atoms("Ag3", positions=[[0, 0, 0], [2.7, 0, 0], [1.35, 2.3, 0]])
    atoms.info["total_charge"] = charge
    return atoms


def _energy(spk, model, charge, tmp_path, charged=True):
    from baselines.longrange.addons.charge_embed import make_charged_calculator

    path = str(tmp_path / "m.pt")
    torch.save(model, path)
    nl = spk.transform.ASENeighborList(cutoff=5.0)
    calc_cls = make_charged_calculator if charged else spk.interfaces.SpkCalculator
    atoms = _ag3(charge)
    atoms.calc = calc_cls(model_file=path, neighbor_list=nl, energy_key="energy", force_key="forces", energy_unit="eV", position_unit="Ang",
                          device="cpu", dtype=torch.float32)
    return atoms.get_potential_energy()


@pytest.mark.parametrize("kind", ["schnet", "painn"])
def test_tiny_backbone_forward_separates_ag3_charges_and_matches_plain_at_zero(kind, tmp_path):
    spk = _spk()
    plain = _nnp(spk, kind, "none")
    charged = copy.deepcopy(plain)
    charged.representation = ChargeConditioned(charged.representation)
    e_plus, e_minus = (_energy(spk, charged, q, tmp_path) for q in (1.0, -1.0))
    assert abs(e_plus - e_minus) > 1e-6
    assert e_plus == _energy(spk, charged, 1.0, tmp_path)
    assert _energy(spk, charged, 0.0, tmp_path) == _energy(spk, plain, 0.0, tmp_path, charged=False)
    assert _energy(spk, plain, 1.0, tmp_path, charged=False) == _energy(spk, plain, -1.0, tmp_path, charged=False)


def test_charged_model_without_charge_input_raises():
    spk = _spk()
    model = _nnp(spk, "schnet", "embed")
    with pytest.raises(KeyError, match="total_charge"):
        model.representation({})


def test_database_stores_the_charge_property(tmp_path, monkeypatch):
    spk = _spk()
    from baselines.export.extxyz import write_extxyz

    pos = np.random.default_rng(0).normal(size=(3, 3))
    frame = lambda q: {"atomic_numbers": [47, 47, 47], "positions": pos, "energy": 1.0, "forces": np.zeros((3, 3)), "charge": q}  # noqa: E731
    for name, q in (("train", 1.0), ("val", -1.0), ("test", 0.0)):
        write_extxyz(str(tmp_path / f"{name}.xyz"), [frame(q)])
    import json

    (tmp_path / "split.json").write_text(json.dumps({"species": ["Ag"], "fixed_composition": True, "splits": {}}))
    summary = sw.build_database(str(tmp_path), str(tmp_path / "db"), charge="embed")
    db = spk.data.ASEAtomsData(summary["db"])
    assert [float(db[i]["total_charge"].reshape(-1)[0]) for i in range(3)] == [1.0, -1.0, 0.0]
    assert summary["charge"] == "embed"


@pytest.mark.parametrize("model", ["schnet", "painn"])
def test_native_trainer_runs_with_the_embedding_and_the_calculator_reads_the_charge(tmp_path, monkeypatch, model):
    _spk()
    import os

    from baselines.evaluation.evaluate import evaluate_file
    from baselines.export.extxyz import read_extxyz, write_extxyz
    from baselines.tests.test_nequip_wrapper import _export
    from baselines.tests.test_schnetpack_wrapper import SRC, TINY

    monkeypatch.setenv("PYTHONPATH", SRC)
    data, run = _export(tmp_path, monkeypatch), str(tmp_path / "run")
    for name in ("train", "val", "test"):
        path = os.path.join(data, f"{name}.xyz")
        frames = read_extxyz(path)
        write_extxyz(path, [{"atomic_numbers": a.get_atomic_numbers(), "positions": a.positions, "energy": a.info["REF_energy"],
                             "forces": a.arrays["REF_forces"], "charge": float(i % 2 * 2 - 1)} for i, a in enumerate(frames)])
    rc = sw.run(model, data, run, 0, charge="embed", device="cpu", epochs=2, batch_size=3, cutoff=3.0, overrides=TINY)
    assert rc == 0 and os.path.exists(sw.best_model_path(run))
    m = evaluate_file(sw.load_calculator(run), os.path.join(data, "test.xyz"))
    assert set(m["energy_mae_meV_by_charge"]) == {"-1", "+1"} and np.isfinite(m["energy_mae_meV"])
