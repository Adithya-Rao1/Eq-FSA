"""CLI, end-to-end run and kill-and-resume checks for the 4G-HDNNP wrapper."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

import pytest
import torch

pytest.importorskip("ase")

from baselines.longrange.standalone.hdnnp4g_calc import load_model  # noqa: E402
from baselines.longrange.standalone.hdnnp4g_data import load_frames, make_batch  # noqa: E402
from baselines.tests.hdnnp4g_fixtures import write_export  # noqa: E402
from baselines.trainers import hdnnp4g_wrapper as w  # noqa: E402

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _cmd(data, run, *extra):
    return [sys.executable, "-m", "baselines.trainers.hdnnp4g_wrapper", "--data-dir", data, "--run-dir", run, "--hidden", "6,6", "--lr", "5e-3",
            "--batch-size", "3", "--ewald-eps", "1e-6", *extra]


def _env():
    return {**os.environ, "PYTHONPATH": SRC}


def test_dry_run_prints_the_configuration_and_creates_nothing(tmp_path, capsys):
    data = write_export(tmp_path / "data")
    run = tmp_path / "run"
    assert w.main(["--data-dir", data, "--run-dir", str(run), "--dry-run", "--epochs", "3", "--r-cut", "4.0", "--hidden", "10,10"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["config"]["species"] == [1, 6, 8] and out["config"]["hidden"] == [10, 10] and out["train"]["epochs"] == 3
    assert out["config"]["symmetry"]["r_cut"] == 4.0 and out["charge_key"] == "REF_charges" and not run.exists()


def test_two_epoch_end_to_end_run_writes_metrics_and_reloads(tmp_path):
    data = write_export(tmp_path / "data")
    run = str(tmp_path / "run")
    subprocess.run(_cmd(data, run, "--epochs", "2"), check=True, env=_env(), cwd=SRC)
    assert os.path.exists(f"{run}/TRAIN_DONE") and os.path.exists(f"{run}/model.pt")
    metrics = json.load(open(f"{run}/metrics.json"))
    print({k: metrics["test"][k] for k in ("n_structures", "energy_mae_meV", "force_mae_meV_per_A")})
    assert metrics["model"] == "hdnnp4g" and metrics["test"]["n_structures"] == 2 and metrics["val"]["n_structures"] == 2
    assert metrics["train_invocations"] == 1 and metrics["provenance"]["config"]["config"]["species"] == [1, 6, 8]
    calc = w.load_calculator(run)
    from ase.io import read

    a = read(f"{data}/test.xyz", index=0)
    a.calc = calc
    model = load_model(f"{run}/model.pt")
    batch, _ = make_batch(load_frames(f"{data}/test.xyz")[:1])
    assert abs(a.get_potential_energy() - float(model.energy(batch))) < 1e-9
    assert a.get_charges().shape == (len(a),) and abs(a.get_charges().sum() - a.info["total_charge"]) < 1e-9
    again = subprocess.run(_cmd(data, run, "--epochs", "2", "--skip-eval"), check=True, env=_env(), cwd=SRC, capture_output=True, text=True)
    assert "nothing to train" in again.stdout


def test_sigkill_then_restart_resumes_step_and_optimizer(tmp_path):
    data = write_export(tmp_path / "data")
    full, killed = str(tmp_path / "full"), str(tmp_path / "killed")
    subprocess.run(_cmd(data, full, "--epochs", "8", "--skip-eval"), check=True, env=_env(), cwd=SRC)
    proc = subprocess.Popen(_cmd(data, killed, "--epochs", "8", "--skip-eval"), env=_env(), cwd=SRC, stdout=subprocess.DEVNULL)
    log = f"{killed}/train_log.jsonl"
    deadline = time.time() + 120
    while time.time() < deadline and not (os.path.exists(log) and len(open(log).read().splitlines()) >= 2):
        time.sleep(0.02)
    proc.send_signal(signal.SIGKILL)
    proc.wait()
    done = len(open(log).read().splitlines())
    assert proc.returncode == -signal.SIGKILL and not os.path.exists(f"{killed}/TRAIN_DONE") and done < 8, "process finished before the kill"
    out = subprocess.run(_cmd(data, killed, "--epochs", "8", "--skip-eval"), check=True, env=_env(), cwd=SRC, capture_output=True, text=True).stdout
    ck = torch.load(f"{killed}/checkpoint_latest.pt", weights_only=True)
    a, b = load_model(f"{full}/model.pt"), load_model(f"{killed}/model.pt")
    diff = max(float((x - y).abs().max()) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    steps = {s["step"].item() for s in ck["optimizer"]["state"].values()}
    print(f"killed after {done} logged epochs; restart output: {[l for l in out.splitlines() if 'resumed' in l]}; Adam steps {steps}; max parameter diff {diff:.2e}")
    assert "resumed at epoch" in out and ck["epoch"] == 7 and steps == {ck["step"]} and ck["step"] == 8 * 2 and diff == 0.0
