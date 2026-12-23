"""Tiny real trainings with --train-fraction: MACE, SchNetPack, 4G-HDNNP and LODE train on exactly ceil(fraction * n) frames and a restart reuses the subset."""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pytest

pytest.importorskip("ase")
torch = pytest.importorskip("torch")

import baselines  # noqa: E402
from baselines.tests.test_nequip_wrapper import _export  # noqa: E402  (fake dataset -> exported splits, 9 train / 3 val / 3 test)
from baselines.trainers import train_fraction as tf  # noqa: E402

SRC = os.path.dirname(os.path.dirname(os.path.abspath(baselines.__file__)))
FRACTION, N_SUB = 0.5, 5


def test_mace_trains_on_the_subset(tmp_path, monkeypatch):
    pytest.importorskip("mace")
    from baselines.trainers import mace_wrapper as mw

    data, run = _export(tmp_path, monkeypatch), str(tmp_path / "run")
    rc = mw.run(data, run, 0, device="cpu", epochs=1, batch_size=4, r_max=3.0, num_channels=8, max_l=1, num_interactions=2, dtype="float64", ema=False,
                train_fraction=FRACTION)
    assert rc == 0 and os.path.exists(mw.final_model_path(run))
    log = "".join(open(p).read() for p in glob.glob(os.path.join(run, "logs", "*.log")))
    assert f"train={N_SUB}, valid=3, tests=[Default_default: 3]" in log, log[-3000:]
    assert tf.record_fields(run, FRACTION)["n_train"] == N_SUB


def test_schnetpack_trains_on_the_subset(tmp_path, monkeypatch):
    from baselines.trainers import schnetpack_wrapper as sw
    from baselines.trainers.spk_launch import ensure_schnetpack_importable

    ensure_schnetpack_importable()
    pytest.importorskip("schnetpack")
    monkeypatch.setenv("PYTHONPATH", SRC)
    tiny = {"model.representation.n_atom_basis": 8, "model.representation.n_interactions": 1, "model.representation.radial_basis.n_rbf": 6}
    data, run = _export(tmp_path, monkeypatch), str(tmp_path / "run")
    assert sw.run("schnet", data, run, 0, device="cpu", epochs=2, batch_size=3, cutoff=3.0, overrides=tiny, train_fraction=FRACTION) == 0
    split = np.load(os.path.join(run, "spk_data", "split.npz"))
    assert len(split["train_idx"]) == N_SUB and os.path.exists(sw.best_model_path(run))
    meta = json.load(open(os.path.join(run, "wrapper.json")))
    assert meta["n_train"] == N_SUB and meta["train_fraction"] == FRACTION


def test_hdnnp4g_trains_on_the_subset_and_evaluates_the_full_test_set(tmp_path, monkeypatch):
    from baselines.trainers import hdnnp4g_wrapper as hw

    data, run = _export(tmp_path, monkeypatch), str(tmp_path / "run")
    args = ["--data-dir", data, "--run-dir", run, "--hidden", "6,6", "--lr", "5e-3", "--batch-size", "2", "--epochs", "2", "--device", "cpu",
            "--train-fraction", str(FRACTION), "--ewald-eps", "1e-6"]
    assert hw.main(args) == 0
    blob = torch.load(os.path.join(run, "model.pt"), weights_only=True)
    assert blob["meta"]["step"] == 2 * -(-N_SUB // 2)  # two epochs of ceil(5 / 2) batches
    metrics = json.load(open(os.path.join(run, "metrics.json")))
    assert metrics["test"]["n_structures"] == 3 and metrics["val"]["n_structures"] == 3 and metrics["export_dir"] == data
    assert metrics["provenance"]["config"]["n_train"] == N_SUB


def test_lode_trains_on_the_subset_and_a_restart_reuses_it(tmp_path, monkeypatch, capsys):
    from baselines.trainers import lode_wrapper as lw

    data, run = _export(tmp_path, monkeypatch), tmp_path / "run"
    small = ["--device", "cpu", "--r-cut", "3.0", "--n-radial-sr", "3", "--l-max", "1", "--n-radial-lr", "2", "--lr-radius", "2.5", "--hidden", "8",
             "--batch-size", "2", "--train-fraction", str(FRACTION), "--seed", "3", "--skip-eval"]
    assert lw.main(["--data-dir", data, "--run-dir", str(run), "--epochs", "1", *small]) == 0
    assert f"{N_SUB} train / 3 val frames" in capsys.readouterr().out
    first = (run / tf.SUBSET_DIR / "train.xyz").read_text()
    ck = torch.load(run / "checkpoints" / "last.pt", weights_only=True)
    assert ck["step"] == -(-N_SUB // 2)
    (run / lw.TRAIN_DONE).unlink()
    assert lw.main(["--data-dir", data, "--run-dir", str(run), "--epochs", "2", *small]) == 0  # resumes from the epoch-1 checkpoint
    out = capsys.readouterr().out
    assert "resuming at epoch 1" in out and f"{N_SUB} train / 3 val frames" in out
    assert (run / tf.SUBSET_DIR / "train.xyz").read_text() == first
