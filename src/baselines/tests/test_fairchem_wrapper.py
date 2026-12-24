from __future__ import annotations

import os
import re

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("yaml")

import baselines  # noqa: E402
from baselines.tests.test_nequip_wrapper import _export  # noqa: E402  (fake dataset -> exported splits)
from baselines.trainers import fairchem_wrapper as fw  # noqa: E402

SRC = os.path.dirname(os.path.dirname(os.path.abspath(baselines.__file__)))
TINY = dict(num_layers=1, sphere_channels=8, attn_hidden_channels=8, num_heads=2, attn_alpha_channels=4, attn_value_channels=2,
            ffn_hidden_channels=8, lmax_list=[2], mmax_list=[1], edge_channels=8, num_distance_basis=8, grid_resolution=14,
            max_neighbors=20)


def _summary(tmp_path, monkeypatch, cutoff=3.0, **kw):
    data = _export(tmp_path, monkeypatch, **kw)
    return data, fw.build_databases(data, str(tmp_path / "db"), cutoff)


def test_pad_cell_keeps_geometry_and_separates_periodic_images():
    from ase import Atoms

    g = np.random.default_rng(0)
    a = Atoms("OHH", positions=g.normal(size=(3, 3)))
    pad = 4.0
    b = fw.pad_cell(a, pad)
    assert b.pbc.all() and not a.pbc.any()  # input untouched
    np.testing.assert_allclose(b.get_all_distances(), a.get_all_distances(), atol=1e-12)  # rigid translation only
    extent = np.ptp(a.get_positions(), axis=0)
    np.testing.assert_allclose(np.diag(b.cell), extent + 2 * pad, atol=1e-12)
    # Closest approach between an atom and any periodic image of any atom is >= 2*pad, so with pad = cutoff nothing interacts with an image.
    d = b.get_all_distances(mic=True)
    images = [np.linalg.norm(b.get_positions()[:, None] - b.get_positions()[None] + np.array(s) @ b.cell.array, axis=-1)
              for s in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]]
    assert min(im.min() for im in images) >= 2 * pad - 1e-9
    assert d.shape == (3, 3)


def test_pad_cell_keeps_the_lattice_of_a_periodic_frame_and_still_pads_molecules():
    from ase import Atoms

    cell = np.array([[6.0, 0.0, 0.0], [1.0, 7.0, 0.0], [0.0, 0.5, 8.0]])
    periodic = Atoms("NaCl", positions=[[0.5, 0.5, 0.5], [3.0, 3.5, 4.0]], cell=cell, pbc=True)
    out = fw.pad_cell(periodic, 4.0)
    np.testing.assert_array_equal(out.cell.array, cell)
    np.testing.assert_array_equal(out.get_positions(), periodic.get_positions())
    assert out.pbc.all() and out is not periodic
    molecule = Atoms("OHH", positions=np.random.default_rng(1).normal(size=(3, 3)))
    padded = fw.pad_cell(molecule, 4.0)
    assert padded.pbc.all() and np.diag(padded.cell).min() >= 8.0


def test_database_matches_exported_files(tmp_path, monkeypatch):
    import ase.db

    from baselines.export.extxyz import ENERGY_KEY, FORCES_KEY, read_extxyz

    data, s = _summary(tmp_path, monkeypatch)
    assert s["has_forces"] and s["counts"] == {"train": 9, "val": 3, "test": 3}
    assert s["avg_num_nodes"] == 3.0 and 0 < s["avg_degree"] <= 2.0  # 3 atoms: at most 2 neighbours each
    ref = read_extxyz(os.path.join(data, "test.xyz"))[1]
    row = list(ase.db.connect(s["paths"]["test"]).select())[1]
    atoms = row.toatoms(add_additional_information=False)
    shift = fw.reference_shift(ref, s["atomrefs"])
    assert atoms.pbc.all() and atoms.get_potential_energy() + shift == pytest.approx(ref.info[ENERGY_KEY], abs=1e-9, rel=0)  # float64 sum, not bit-exact
    np.testing.assert_array_equal(atoms.get_forces(), ref.arrays[FORCES_KEY])
    assert atoms.get_atomic_numbers().tolist() == ref.get_atomic_numbers().tolist()


def test_energy_only_config_has_no_force_head_and_valid_normalizer(tmp_path, monkeypatch):
    _, s = _summary(tmp_path, monkeypatch, forces=False, varying=True)
    c = fw.build_config(s, str(tmp_path / "run"), epochs=1, batch_size=3)
    assert c["trainer"] == "energy" and list(c["model"]["heads"]) == ["energy"] and list(c["outputs"]) == ["energy"]
    assert c["dataset"]["train"]["a2g_args"]["r_forces"] is False and c["model"]["backbone"]["regress_forces"] is False
    fit = c["dataset"]["train"]["transforms"]["normalizer"]["fit"]
    assert fit["targets"] == ["energy"] and fit["override_values"] == {}  # must be a dict, not None (library bug otherwise)
    assert "element_references" in c["dataset"]["train"]["transforms"]  # composition varies


def test_forces_config_and_fixed_composition(tmp_path, monkeypatch):
    _, s = _summary(tmp_path, monkeypatch)
    c = fw.build_config(s, str(tmp_path / "run"), epochs=1, batch_size=3)
    assert c["trainer"] == "forces" and set(c["model"]["heads"]) == {"energy", "forces"}
    assert c["outputs"]["energy"]["property"] == "energy" and c["outputs"]["forces"]["property"] == "forces"
    t = c["dataset"]["train"]["transforms"]
    assert "element_references" not in t and t["normalizer"]["fit"]["override_values"] == {"forces": {"mean": 0.0}}
    assert c["model"]["backbone"]["avg_num_nodes"] == 3.0 and c["task"]["prediction_dtype"] == "float32"
    assert c["dataset"]["val"]["no_shuffle"] and c["dataset"]["test"]["no_shuffle"] and "no_shuffle" not in c["dataset"]["train"]  # one-frame val split crashes create_dataset


def test_scheduler_milestones_respect_the_library_100_step_minimum(tmp_path, monkeypatch):
    _, s = _summary(tmp_path, monkeypatch)
    short = fw.build_config(s, str(tmp_path / "r"), epochs=2, batch_size=3)["optim"]
    assert short["lr_milestones"] == [] and short["warmup_steps"] >= 1
    s["counts"]["train"] = 10_000
    long = fw.build_config(s, str(tmp_path / "r"), epochs=5, batch_size=10)["optim"]  # 5000 steps
    assert long["lr_milestones"] == sorted(long["lr_milestones"]) and min(long["lr_milestones"]) >= 100
    assert long["lr_milestones"] == [3000, 4000, 4750] and long["warmup_steps"] == 500


def test_command_resumes_only_when_a_checkpoint_exists(tmp_path):
    run = str(tmp_path / "run")
    assert "--checkpoint" not in fw.build_command("c.yml", run, 3, "cuda", resume=False)
    cmd = fw.build_command("c.yml", run, 3, "cpu", resume=True)
    assert cmd[cmd.index("--checkpoint") + 1] == os.path.join(fw.checkpoint_dir(run), "checkpoint.pt")
    assert "--cpu" in cmd and cmd[cmd.index("--seed") + 1] == "3" and cmd[cmd.index("--timestamp-id") + 1] == fw.TIMESTAMP_ID


def test_finished_run_is_a_noop(tmp_path):
    (tmp_path / fw.TRAIN_DONE).write_bytes(b"")
    assert fw.run("D", str(tmp_path), 0) == 0  # returns before touching the (nonexistent) data dir


def test_dry_run_writes_config_and_databases_only(tmp_path, monkeypatch, capsys):
    data = _export(tmp_path, monkeypatch)
    assert fw.run(data, str(tmp_path / "run"), 0, dry_run=True, cutoff=3.0, device="cpu") == 0
    assert os.path.exists(tmp_path / "run" / "config.yml") and os.path.exists(tmp_path / "run" / "fc_data" / "train.db")
    assert not os.path.exists(tmp_path / "run" / fw.TRAIN_DONE) and "baselines.trainers.fc_launch" in capsys.readouterr().out


def _last(pattern: str, text: str) -> float:
    return float(re.findall(pattern, text)[-1])


@pytest.mark.parametrize("forces,varying", [(True, False), (False, True)], ids=["forces_fixed", "energy_only_varying"])
def test_native_trainer_trains_and_calculator_reproduces_its_validation_metrics(tmp_path, monkeypatch, capfd, forces, varying):
    pytest.importorskip("fairchem.core")
    monkeypatch.setenv("PYTHONPATH", SRC)
    from baselines.evaluation.evaluate import evaluate_calculator
    from baselines.export.extxyz import read_extxyz

    data, run = _export(tmp_path, monkeypatch, forces=forces, varying=varying), str(tmp_path / "run")
    rc = fw.run(data, run, 0, device="cpu", cutoff=3.0, epochs=2, batch_size=3, model_overrides=TINY)
    log = capfd.readouterr()
    text = log.out + log.err
    assert rc == 0 and os.path.exists(fw.best_checkpoint_path(run)) and os.path.exists(os.path.join(run, fw.TRAIN_DONE))
    m = evaluate_calculator(fw.load_calculator(run), read_extxyz(os.path.join(data, "val.xyz")))
    assert m["energy_mae_meV"] / 1000 == pytest.approx(_last(r"energy_mae: ([0-9.]+)", text), abs=5e-5)
    if forces:
        assert m["force_mae_meV_per_A"] / 1000 == pytest.approx(_last(r"forces_mae: ([0-9.]+)", text), abs=5e-5)
    else:
        assert "force_mae_meV_per_A" not in m


def test_resume_loads_the_checkpoint(tmp_path, monkeypatch, capfd):
    pytest.importorskip("fairchem.core")
    monkeypatch.setenv("PYTHONPATH", SRC)
    data, run = _export(tmp_path, monkeypatch), str(tmp_path / "run")
    kw = dict(device="cpu", cutoff=3.0, batch_size=3, model_overrides=TINY)
    assert fw.run(data, run, 0, epochs=1, **kw) == 0
    capfd.readouterr()
    os.remove(os.path.join(run, fw.TRAIN_DONE))  # simulate a requeued job that did not finish
    assert fw.run(data, run, 0, epochs=2, **kw) == 0
    out = capfd.readouterr()
    assert "Loading checkpoint from" in out.out + out.err


def test_cli_exposes_ema_decay_and_loss_coefficients_with_unchanged_defaults():
    from baselines.trainers import fairchem_wrapper as fw

    a = fw.build_parser().parse_args(["--data-dir", "d", "--run-dir", "r"])
    assert (a.ema_decay, a.energy_coeff, a.forces_coeff) == (0.99, 20.0, 100.0)  # chosen from the rMD17 aspirin runs; see the flag help text
    b = fw.build_parser().parse_args(["--data-dir", "d", "--run-dir", "r", "--ema-decay", "0.99", "--energy-coeff", "20", "--forces-coeff", "10"])
    assert (b.ema_decay, b.energy_coeff, b.forces_coeff) == (0.99, 20.0, 10.0)


def test_equiformerv2_uses_the_direct_force_head_and_the_stock_forces_trainer(tmp_path, monkeypatch):
    # EquiformerV2 as published predicts forces with a separate head (not -dE/dx)
    data, s = _summary(tmp_path, monkeypatch)
    c = fw.build_config(s, str(tmp_path / "run"), epochs=1, batch_size=3)
    assert c["model"]["heads"] == {"energy": {"module": "equiformer_v2_energy_head"}, "forces": {"module": "equiformer_v2_force_head"}}
    assert c["trainer"] == "forces" and c["model"]["backbone"]["regress_forces"] is True
    run = str(tmp_path / "run")
    assert fw.run(data, run, 0, dry_run=True, cutoff=3.0, epochs=1, batch_size=3) == 0
    import json
    meta = json.load(open(os.path.join(run, "wrapper.json")))
    assert {k: meta[k] for k in ("cutoff", "has_forces")} == {"cutoff": 3.0, "has_forces": True} and set(meta["atomrefs"]) == {"1", "8"}
    assert "fairchem_conservative" not in " ".join(fw.build_command("c.yml", run, 0, "cpu", False))
    assert not hasattr(fw, "trainer_name") and "--conservative" not in fw.build_parser().format_help()


def test_resume_patch_restores_training_state_by_default():
    from baselines.trainers.fc_launch import patch_resume

    class Trainer:
        def load_checkpoint(self, checkpoint_path, checkpoint=None, inference_only=None):
            self.seen = inference_only

    patch_resume(Trainer)
    patch_resume(Trainer)
    t = Trainer()
    t.load_checkpoint("p")
    assert t.seen is False
    t.load_checkpoint("p", inference_only=True)
    assert t.seen is True


def _total_energy_export(tmp_path, n=(9, 3, 3)):
    from baselines.export.longrange_export import write_splits

    rng = np.random.default_rng(0)
    frames = {}
    for name, count in zip(("train", "val", "test"), n):
        frames[name] = [{"atomic_numbers": [8, 1, 1], "positions": rng.normal(size=(3, 3)), "energy": -14000.123456789 + 1e-4 * k,
                         "forces": rng.normal(size=(3, 3)), "charge": 0.0} for k in range(count)]
    out = str(tmp_path / "tot")
    os.makedirs(out)
    write_splits(frames, out, "tot", "tot")
    return out, frames


def test_totals_of_1e4_eV_keep_sub_0p1_meV_resolution_through_the_library_float32_cast(tmp_path):
    import ase.db
    import torch
    from ase import Atoms

    out, frames = _total_energy_export(tmp_path)
    s = fw.build_databases(out, str(tmp_path / "db"), 3.0)
    ref = np.array([f["energy"] for f in frames["test"]])
    stored = np.array([row.energy for row in ase.db.connect(s["paths"]["test"]).select()])
    seen_by_library = torch.tensor(stored, dtype=torch.float32).double().numpy()  # fairchem batches the target as float32
    shift = fw.reference_shift(Atoms("OH2"), s["atomrefs"])
    assert np.abs(seen_by_library + shift - ref).max() < 1e-5  # 0.01 meV; a raw float32 total is off by up to 0.5 meV
    assert np.abs(stored).max() < 1.0
    assert np.abs(np.float32(ref) - ref).max() > 1e-4  # the unshifted totals would not survive the cast
