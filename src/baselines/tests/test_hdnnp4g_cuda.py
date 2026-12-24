"""CUDA path of the 4G-HDNNP: CPU/GPU equivalence, cross-device checkpoints, resume and the wrapper's --device option."""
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

from baselines.contract.batch import collate  # noqa: E402
from baselines.longrange.standalone.hdnnp4g import build_hdnnp4g  # noqa: E402
from baselines.longrange.standalone.hdnnp4g_calc import load_model, save_model  # noqa: E402
from baselines.longrange.standalone.hdnnp4g_data import load_frames, make_batch  # noqa: E402
from baselines.longrange.standalone.hdnnp4g_train import TrainConfig, train  # noqa: E402
from baselines.tests.hdnnp4g_fixtures import small_model, structures, teacher_frames, write_export  # noqa: E402
from baselines.trainers import hdnnp4g_wrapper as w  # noqa: E402

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
QUIET = lambda *_: None  # noqa: E731

# Run-to-run noise of the GPU training loop: measured <= 8e-16 on the parameters after 12 Adam steps (backward of the indexing ops accumulates with
# atomics in an order that varies between runs; use_deterministic_algorithms did not remove it). Parameters are O(0.1-1), so this is a few ulp.
# A lost optimizer state or a restart from the wrong step moves the parameters by ~1e-3, so 1e-13 still separates the two by 10 orders of magnitude.
GPU_RESUME_TOL = 1e-13


def _trained(frames, device, epochs, run_dir, init_seed=3, **kw):
    model = small_model(init_seed).to(device)
    train(model, frames, [], run_dir, TrainConfig(epochs=epochs, batch_size=3, lr=5e-3, seed=0, **kw), log=QUIET)
    return model


def _flat(model):
    return torch.cat([v.detach().cpu().flatten() for v in model.state_dict().values()])


def _energy_forces(model, batch):
    dev = next(model.parameters()).device
    pos = batch.positions.to(dev).clone().requires_grad_(True)
    parts = model.parts(batch.replace(**{k: v.to(dev) for k, v in batch.__dict__.items()}).replace(positions=pos))
    energy = parts["e_elec"] + parts["e_short"]
    (grad,) = torch.autograd.grad(energy.sum(), pos)
    return energy.detach().cpu(), -grad.detach().cpu(), parts["q"].detach().cpu(), parts["chi"].detach().cpu()


def _twin(model, device):
    other = type(model)(model.cfg)
    other.load_state_dict(model.state_dict())
    return other.to(device)


def test_resolve_device_auto_and_missing_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert w.resolve_device("auto") == "cpu" and w.resolve_device("cpu") == "cpu"
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        w.resolve_device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert w.resolve_device("auto") == "cuda" and w.resolve_device("cuda:0") == "cuda:0"


def test_default_device_stays_cpu():
    assert w.build_parser().parse_args(["--data-dir", "d", "--run-dir", "r"]).device == "cpu"


@needs_cuda
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_cuda_matches_cpu_for_energy_forces_charges(dtype):
    model = small_model(1, dtype=dtype)
    model.sf_mean.normal_(0, 0.1)
    model.sf_std.uniform_(0.5, 1.5)
    model.e0.normal_()
    batch = collate(structures(0), getattr(torch, dtype))  # one periodic graph and two molecules with total charge +1 and -1
    ref = _energy_forces(model, batch)
    got = _energy_forces(_twin(model, "cuda"), batch)
    errs = {n: float((a - b).abs().max()) for n, a, b in zip(("energy", "forces", "q", "chi"), ref, got)}
    print(dtype, {k: f"{v:.2e}" for k, v in errs.items()}, "scales", {n: f"{float(a.abs().max()):.2e}" for n, a in zip(("energy", "forces", "q", "chi"), ref)})
    # float64: both devices evaluate the same formulas, so only summation order differs (measured <= 1.3e-15); 1e-12 allows for larger systems.
    # float32: measured <= 1.1e-7 (about one float32 ulp of the largest value); the bound is 100 ulp of float32 relative to each scale.
    for name, a in zip(("energy", "forces", "q", "chi"), ref):
        tol = 1e-12 if dtype == "float64" else 100 * torch.finfo(torch.float32).eps * max(float(a.abs().max()), 1.0)
        assert errs[name] <= tol, (name, errs[name], tol)


@needs_cuda
def test_everything_stays_on_the_device_and_gradients_flow():
    model = small_model(2).cuda()
    frames = teacher_frames(4)
    batch, tgt = make_batch(frames, torch.float64, "cuda")
    assert batch.positions.is_cuda and batch.cell.is_cuda and batch.pbc.is_cuda and tgt.energy.is_cuda and tgt.forces.is_cuda and tgt.charges.is_cuda
    parts = model.parts(batch)
    assert all(v.is_cuda for v in parts.values())
    parts["e_elec"].sum().backward()
    assert all(p.grad is not None and p.grad.is_cuda for p in model.chi_net.parameters())
    # CPU frames and CPU model are untouched by the device argument
    cpu_batch, cpu_tgt = make_batch(frames, torch.float64)
    assert not cpu_batch.positions.is_cuda and not cpu_tgt.energy.is_cuda


@needs_cuda
def test_calculator_on_cuda_matches_cpu(tmp_path):
    from ase.io import read

    from baselines.longrange.standalone.hdnnp4g_calc import make_calculator

    data = write_export(tmp_path / "data")
    model = small_model(4)
    a = read(f"{data}/test.xyz", index=0)
    res = {}
    for dev in ("cpu", "cuda"):
        a.calc = make_calculator(_twin(model, dev))
        res[dev] = (a.get_potential_energy(), a.get_forces(), a.get_charges())
    errs = [abs(res["cpu"][0] - res["cuda"][0]), float(abs(res["cpu"][1] - res["cuda"][1]).max()), float(abs(res["cpu"][2] - res["cuda"][2]).max())]
    print("calculator cpu vs cuda: energy, forces, charges", [f"{e:.2e}" for e in errs])
    assert max(errs) < 1e-12  # same bound and reasoning as the float64 equivalence test


@needs_cuda
@pytest.mark.parametrize("src,dst", [("cuda", "cpu"), ("cpu", "cuda")])
def test_model_file_loads_across_devices(tmp_path, src, dst):
    frames = teacher_frames(6)
    model = _trained(frames, src, 2, str(tmp_path / "run"))
    path = str(tmp_path / "model.pt")
    save_model(path, model)
    loaded = load_model(path, dst)
    assert next(loaded.parameters()).device.type == dst
    assert torch.equal(_flat(model), _flat(loaded)), "parameters must survive the device change bit for bit"
    batch, _ = make_batch(frames[:3], torch.float64)
    e0 = _energy_forces(model, batch)[0]
    e1 = _energy_forces(loaded, batch)[0]
    print(f"model.pt written on {src}, loaded on {dst}: energy difference {float((e0 - e1).abs().max()):.2e}")
    assert float((e0 - e1).abs().max()) < 1e-12


@needs_cuda
@pytest.mark.parametrize("first,second", [("cuda", "cpu"), ("cpu", "cuda")])
def test_training_checkpoint_resumes_on_the_other_device(tmp_path, first, second):
    frames = teacher_frames(6)
    run = str(tmp_path / "run")
    _trained(frames, first, 3, run)
    resumed = small_model(99).to(second)
    out = train(resumed, frames, [], run, TrainConfig(epochs=6, batch_size=3, lr=5e-3, seed=0), log=QUIET)
    ck = torch.load(f"{run}/checkpoint_latest.pt", map_location="cpu", weights_only=True)
    steps = {s["step"].item() for s in ck["optimizer"]["state"].values()}
    moments = {s["exp_avg"].device.type for s in ck["optimizer"]["state"].values()}
    ref = _trained(frames, second, 6, str(tmp_path / "ref"))
    diff = float((_flat(resumed) - _flat(ref)).abs().max())
    print(f"3 epochs on {first}, resumed on {second} to 6: step {out['step']}, Adam steps {steps}, moments on {moments}, parameter diff to a {second}-only run {diff:.2e}")
    assert out["step"] == 12 and steps == {12} and next(resumed.parameters()).device.type == second
    # Measured 1.1e-15 (the devices differ in summation order only); a wrong restore moves the parameters by ~1e-3, so 1e-12 keeps 1000x margin on the noise.
    assert diff < 1e-12


@needs_cuda
def test_cuda_resume_restores_step_and_optimizer(tmp_path):
    frames = teacher_frames(6)
    full = _trained(frames, "cuda", 6, str(tmp_path / "full"))
    again = _trained(frames, "cuda", 6, str(tmp_path / "again"))
    _trained(frames, "cuda", 3, str(tmp_path / "part"))
    resumed = small_model(99).cuda()
    out = train(resumed, frames, [], str(tmp_path / "part"), TrainConfig(epochs=6, batch_size=3, lr=5e-3, seed=0), log=QUIET)
    ck = torch.load(tmp_path / "part" / "checkpoint_latest.pt", map_location="cpu", weights_only=True)
    steps = {s["step"].item() for s in ck["optimizer"]["state"].values()}
    floor = float((_flat(full) - _flat(again)).abs().max())
    diff = float((_flat(resumed) - _flat(full)).abs().max())
    print(f"cuda resume: step {out['step']}, Adam steps {steps}, resumed vs uninterrupted {diff:.2e}, two uninterrupted runs {floor:.2e}")
    assert out["step"] == 12 and steps == {12} and diff <= GPU_RESUME_TOL and floor <= GPU_RESUME_TOL


def _cmd(data, run, *extra):
    return [sys.executable, "-m", "baselines.trainers.hdnnp4g_wrapper", "--data-dir", data, "--run-dir", run, "--hidden", "6,6", "--lr", "5e-3",
            "--batch-size", "3", "--ewald-eps", "1e-6", *extra]


def _env():
    return {**os.environ, "PYTHONPATH": SRC, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0")}


@needs_cuda
def test_wrapper_cuda_two_epochs_writes_metrics_and_reloads_on_both_devices(tmp_path):
    from ase.io import read

    data = write_export(tmp_path / "data")
    run = str(tmp_path / "run")
    subprocess.run(_cmd(data, run, "--epochs", "2", "--device", "cuda"), check=True, env=_env(), cwd=SRC)
    metrics = json.load(open(f"{run}/metrics.json"))
    assert os.path.exists(f"{run}/TRAIN_DONE") and metrics["environment"]["device"] == "cuda" and "gpu" in metrics["environment"]
    assert metrics["test"]["n_structures"] == 2 and metrics["val"]["n_structures"] == 2
    a = read(f"{data}/test.xyz", index=0)
    out = {}
    for dev in ("cuda", "cpu"):
        a.calc = w.load_calculator(run, dev)
        out[dev] = (a.get_potential_energy(), a.get_forces())
    d = (abs(out["cuda"][0] - out["cpu"][0]), float(abs(out["cuda"][1] - out["cpu"][1]).max()))
    print("metrics test:", {k: metrics["test"][k] for k in ("n_structures", "energy_mae_meV", "force_mae_meV_per_A")}, "reload cuda vs cpu (energy, forces):", d)
    assert max(d) < 1e-12


# The child stops itself right after the epoch-1 checkpoint is on disk, so the kill lands at a fixed point instead of racing a run of milliseconds-long epochs.
STALL_AFTER_EPOCH_1 = (
    "import sys, time\n"
    "from baselines.longrange.standalone import hdnnp4g_train as t\n"
    "from baselines.trainers import hdnnp4g_wrapper as w\n"
    "real = t._save\n"
    "def stalled(path, payload):\n"
    "    real(path, payload)\n"
    "    if payload['epoch'] == 1:\n"
    "        open(sys.argv[1], 'w').close()\n"
    "        time.sleep(600)\n"
    "t._save = stalled\n"
    "raise SystemExit(w.main(sys.argv[2:]))\n"
)


@needs_cuda
def test_wrapper_sigkill_then_restart_on_cuda_resumes(tmp_path):
    data = write_export(tmp_path / "data")
    full, killed = str(tmp_path / "full"), str(tmp_path / "killed")
    args = ("--epochs", "8", "--skip-eval", "--device", "cuda")
    subprocess.run(_cmd(data, full, *args), check=True, env=_env(), cwd=SRC)
    marker = str(tmp_path / "stalled")
    proc = subprocess.Popen([sys.executable, "-c", STALL_AFTER_EPOCH_1, marker, *_cmd(data, killed, *args)[3:]], env=_env(), cwd=SRC, stdout=subprocess.DEVNULL)
    deadline = time.time() + 600
    try:
        while not os.path.exists(marker):
            assert proc.poll() is None and time.time() < deadline, "run ended or timed out before the epoch-1 checkpoint"
            time.sleep(0.05)
    finally:
        proc.send_signal(signal.SIGKILL)
        proc.wait()
    log = f"{killed}/train_log.jsonl"
    done = len(open(log).read().splitlines())
    assert proc.returncode == -signal.SIGKILL and not os.path.exists(f"{killed}/TRAIN_DONE") and done == 1
    assert torch.load(f"{killed}/checkpoint_latest.pt", map_location="cpu", weights_only=True)["epoch"] == 1
    out = subprocess.run(_cmd(data, killed, *args), check=True, env=_env(), cwd=SRC, capture_output=True, text=True).stdout
    ck = torch.load(f"{killed}/checkpoint_latest.pt", map_location="cpu", weights_only=True)
    a, b = load_model(f"{full}/model.pt"), load_model(f"{killed}/model.pt")
    diff = max(float((x - y).abs().max()) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    steps = {s["step"].item() for s in ck["optimizer"]["state"].values()}
    print(f"cuda: killed after the epoch-1 checkpoint ({done} logged epoch); {[l for l in out.splitlines() if 'resumed' in l]}; Adam steps {steps}; max parameter diff {diff:.2e}")
    assert "resumed at epoch 2, step 4" in out and ck["epoch"] == 7 and steps == {ck["step"]} and ck["step"] == 16 and diff <= GPU_RESUME_TOL  # bound: see GPU_RESUME_TOL
