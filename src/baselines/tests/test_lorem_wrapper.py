from __future__ import annotations

import glob
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import zipfile

import pytest
import yaml

pytest.importorskip("ase")

from baselines.trainers import lorem_wrapper as lw  # noqa: E402
from baselines.trainers.ckpt_guard import is_readable  # noqa: E402
from baselines.trainers.lorem_fixture import TINY_MODEL, logged_epochs, write_tiny_export  # noqa: E402

CLI_MODEL = [f"--{k.replace('_', '-')}={v}" for k, v in TINY_MODEL.items()]
needs_metatrain = pytest.mark.skipif(importlib.util.find_spec("metatrain") is None, reason="metatrain not installed")


def _train(data_dir, run_dir, epochs, seed=0, extra=()):
    argv = ["--data-dir", str(data_dir), "--run-dir", str(run_dir), "--seed", str(seed), "--device", "cpu", "--epochs", str(epochs),
            "--precision", "64", *CLI_MODEL, *extra]
    return lw.main(argv)


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("lorem_data")
    write_tiny_export(str(d))
    return d


def test_dry_run_writes_the_options_and_prints_the_command(data_dir, tmp_path, capsys):
    assert _train(data_dir, tmp_path / "r", epochs=3, extra=["--dry-run"]) == 0
    out = capsys.readouterr().out
    opts = yaml.safe_load((tmp_path / "r" / "options.yaml").read_text())
    arch = opts["architecture"]
    assert arch["name"] == "experimental.lorem" and arch["training"]["num_epochs"] == 3
    assert arch["model"] == {"cutoff": 5.0, "max_degree": 3, "max_degree_lr": 2, "num_features": 16, "num_spherical_features": 4, "num_radial": 8,
                             "num_message_passing": 0}
    assert arch["training"]["loss"] == {"energy": {"type": "mse", "weight": 0.5, "gradients": {"positions": {"type": "mse", "weight": 0.5}}}}
    assert (opts["device"], opts["base_precision"], opts["seed"], opts["final_eval"]) == ("cpu", 64, 0, False)
    train = opts["training_set"]
    assert train["systems"] == {"read_from": os.path.join(str(data_dir), "train.xyz"), "length_unit": "angstrom"}
    assert train["targets"]["energy"] == {"key": "REF_energy", "unit": "eV", "quantity": "energy", "forces": {"key": "REF_forces"}}
    assert opts["validation_set"]["systems"]["read_from"].endswith("val.xyz")
    assert f"-m metatrain train {tmp_path / 'r' / 'options.yaml'} -o model.pt" in out and "--restart" not in out


def test_defaults_are_the_paper_architecture_and_float32():
    opts = lw.build_options("D", 3)
    assert opts["architecture"]["model"] == {"cutoff": 5.0, "max_degree": 6, "max_degree_lr": 2, "num_features": 128, "num_spherical_features": 8,
                                             "num_radial": 32, "num_message_passing": 0}
    assert opts["base_precision"] == 32 and opts["seed"] == 3 and opts["architecture"]["training"]["checkpoint_interval"] == 1


def test_energy_only_data_drops_the_force_target_and_loss():
    opts = lw.build_options("D", 0, has_forces=False)
    assert "forces" not in opts["training_set"]["targets"]["energy"]
    assert "gradients" not in opts["architecture"]["training"]["loss"]["energy"]


def test_unknown_device_or_precision_is_rejected():
    with pytest.raises(ValueError):
        lw.build_options("D", 0, device="tpu")
    with pytest.raises(ValueError):
        lw.build_options("D", 0, precision=16)


def test_command_restarts_from_the_newest_readable_checkpoint(tmp_path):
    run = tmp_path / "r"
    for stamp, name, readable in (("10-00-00", "model_0.ckpt", True), ("10-05-00", "model_1.ckpt", True), ("10-09-00", "model_2.ckpt", False)):
        d = run / "outputs" / "2026-01-01" / stamp
        d.mkdir(parents=True)
        if readable:
            with zipfile.ZipFile(d / name, "w") as z:
                z.writestr("a", "x")
        else:
            (d / name).write_bytes(b"truncated")
        mtime = time.time() + int(name[6])
        os.utime(d / name, (mtime, mtime))
    newest = lw.newest_checkpoint(str(run))
    assert newest.endswith("10-05-00/model_1.ckpt")
    assert (run / "outputs" / "2026-01-01" / "10-09-00" / "model_2.ckpt.corrupt").exists()
    assert lw.build_command("o.yaml", newest)[-2:] == ["--restart", newest]


def test_run_is_a_noop_once_train_done_exists(tmp_path):
    (tmp_path / "TRAIN_DONE").write_text("")
    assert lw.run("missing_dir", str(tmp_path), 0) == 0


@needs_metatrain
def test_end_to_end_trains_exports_evaluates_and_reloads(data_dir, tmp_path, monkeypatch):
    from baselines.evaluation import run_eval

    run = tmp_path / "run"
    assert _train(data_dir, run, epochs=2) == 0
    assert (run / "model.pt").exists() and (run / "TRAIN_DONE").exists() and (run / "model.ckpt").exists()
    assert len(logged_epochs(run)) == 2
    meta = json.loads((run / "wrapper.json").read_text())
    assert meta["architecture"] == "experimental.lorem" and "metatrain" in meta["versions"] and "torch-pme" in meta["versions"]

    monkeypatch.setattr(run_eval, "MODELS", (*run_eval.MODELS, "lorem"))
    monkeypatch.setattr(run_eval, "build_calculator", lambda model, record, run_dir, device: lw.load_calculator(run_dir, device))
    out = tmp_path / "metrics.json"
    result = run_eval.evaluate_run("lorem", str(data_dir), str(run), "cpu", seed=0, out_path=str(out))
    saved = json.loads(out.read_text())
    assert saved["model"] == "lorem" and saved["test"]["n_structures"] == 4 and saved["val"]["n_structures"] == 4
    assert {"energy_mae_meV", "force_mae_meV_per_A"} <= set(saved["test"])
    assert {"git_sha", "data_checksum", "config"} <= set(saved["provenance"]) and result["provenance"]["config"]["seed"] == 0

    second = lw.load_calculator(str(run), "cpu")
    from ase.io import read

    atoms = read(str(data_dir / "test.xyz"), index=0)
    atoms.calc, ref = second, atoms.copy()
    ref.calc = lw.load_calculator(str(run), "cpu")
    assert atoms.get_potential_energy() == ref.get_potential_energy()


@needs_metatrain
def test_kill_then_rerun_restores_optimizer_scheduler_and_epoch(data_dir, tmp_path):
    import torch

    epochs, ref_dir, run = 6, tmp_path / "ref", tmp_path / "run"
    assert _train(data_dir, ref_dir, epochs) == 0
    reference = logged_epochs(ref_dir)

    argv = [sys.executable, "-m", "baselines.trainers.lorem_wrapper", "--data-dir", str(data_dir), "--run-dir", str(run), "--device", "cpu",
            "--epochs", str(epochs), "--precision", "64", *CLI_MODEL]
    proc = subprocess.Popen(argv, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    deadline = time.time() + 300
    try:
        # metatrain writes model_<epoch>.ckpt in place, so the file exists before it is complete; a kill in that window leaves epoch 1 as the newest readable checkpoint
        while not any(is_readable(p) for p in glob.glob(os.path.join(run, "outputs", "*", "*", "model_2.ckpt"))):
            assert proc.poll() is None and time.time() < deadline, "run ended or timed out before the epoch-2 checkpoint"
            time.sleep(0.2)
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    assert not (run / "TRAIN_DONE").exists() and not (run / "model.pt").exists()

    ckpt = lw.newest_checkpoint(str(run))
    state = torch.load(ckpt, weights_only=False, map_location="cpu")
    killed_at = state["epoch"]
    assert killed_at >= 2 and state["optimizer_state_dict"]["state"], "checkpoint must carry the Adam moments"
    assert state["scheduler_state_dict"]["last_epoch"] > 0

    assert _train(data_dir, run, epochs) == 0
    rows = logged_epochs(run)
    resumed = [r for r in rows if r[0] > killed_at]
    assert [r[0] for r in resumed] == list(range(killed_at + 1, epochs)), "restart must continue at the epoch after the checkpoint"
    ref_by_epoch = {e: (lr, loss) for e, lr, loss in reference}
    for e, lr, loss in resumed:
        print(f"epoch {e}: lr resumed {lr:.6e} vs reference {ref_by_epoch[e][0]:.6e}; loss resumed {loss:.8e} vs reference {ref_by_epoch[e][1]:.8e}")
        assert lr == ref_by_epoch[e][0], "scheduler was restarted instead of restored"
    assert (run / "TRAIN_DONE").exists() and (run / "model.pt").exists()


@needs_metatrain
def test_rerun_after_a_kill_during_export_rebuilds_the_model_without_training(data_dir, tmp_path):
    run = tmp_path / "run"
    assert _train(data_dir, run, epochs=2) == 0
    os.remove(run / "model.pt")
    os.remove(run / "TRAIN_DONE")
    before = len(logged_epochs(run))
    assert _train(data_dir, run, epochs=2) == 0
    assert (run / "model.pt").exists() and len(logged_epochs(run)) == before
