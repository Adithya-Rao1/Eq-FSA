"""LODE wrapper: dry run, tiny end-to-end run with metrics.json and reload, kill-and-resume equals an uninterrupted run."""
from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ase")

from baselines.export.extxyz import write_extxyz  # noqa: E402
from baselines.trainers import lode_wrapper as w  # noqa: E402

SMALL = ["--device", "cpu", "--r-cut", "3.0", "--n-radial-sr", "3", "--l-max", "1", "--n-radial-lr", "2", "--lr-radius", "2.5", "--hidden", "8", "--batch-size", "4"]


def _export(tmp_path):
    g = np.random.default_rng(0)
    cell = np.diag([5.0, 5.5, 6.0])
    rec = {"dataset": "toy", "split": "s", "atomic_numbers": [1, 8], "species": ["H", "O"], "splits": {}}
    for name, n in (("train", 6), ("val", 2), ("test", 3)):
        rows = [{"atomic_numbers": [8, 1, 1, 8], "positions": g.uniform(0, 4.5, (4, 3)), "energy": float(g.normal()), "forces": g.normal(size=(4, 3)), "cell": cell, "pbc": [True] * 3, "charge": 0.0}
                for _ in range(n)]
        write_extxyz(str(tmp_path / f"{name}.xyz"), rows)
        rec["splits"][name] = {"file": f"{name}.xyz", "n": n}
    (tmp_path / "split.json").write_text(json.dumps(rec))
    return str(tmp_path)


def test_dry_run_reads_data_and_trains_nothing(tmp_path, capsys):
    data = _export(tmp_path / "d")
    assert w.main(["--data-dir", data, "--run-dir", str(tmp_path / "r"), "--dry-run", *SMALL]) == 0
    assert "6 train / 2 val frames" in capsys.readouterr().out
    assert not (tmp_path / "r" / w.TRAIN_DONE).exists()


def test_end_to_end_writes_metrics_and_model_reloads(tmp_path):
    data, run = _export(tmp_path / "d"), tmp_path / "r"
    assert w.main(["--data-dir", data, "--run-dir", str(run), "--epochs", "2", *SMALL]) == 0
    assert (run / w.TRAIN_DONE).exists() and (run / w.MODEL_FILE).exists()
    m = json.loads((run / "metrics.json").read_text())
    assert m["model"] == "lode" and m["test"]["n_structures"] == 3 and m["test"]["force_mae_meV_per_A"] > 0 and "provenance" in m
    from ase.io import read

    atoms = read(str(tmp_path / "d" / "test.xyz"), index="0")
    atoms.calc = w.load_calculator(str(run), "cpu")
    again = w.load_calculator(str(run), "cpu")
    atoms2 = atoms.copy()
    atoms2.calc = again
    assert atoms.get_potential_energy() == atoms2.get_potential_energy()
    assert w.main(["--data-dir", data, "--run-dir", str(run), "--epochs", "2", *SMALL]) == 0  # finished: no-op


def test_resume_after_a_kill_restores_step_and_optimizer(tmp_path, monkeypatch):
    data = _export(tmp_path / "d")
    full = tmp_path / "full"
    w.main(["--data-dir", data, "--run-dir", str(full), "--epochs", "4", "--skip-eval", *SMALL])
    real, calls = w.train_epoch, {"n": 0}

    def dying(*a, **k):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("killed")
        return real(*a, **k)

    cut = tmp_path / "cut"
    monkeypatch.setattr(w, "train_epoch", dying)
    with pytest.raises(RuntimeError):
        w.main(["--data-dir", data, "--run-dir", str(cut), "--epochs", "4", "--skip-eval", *SMALL])
    monkeypatch.setattr(w, "train_epoch", real)
    ck = torch.load(w.checkpoint_path(str(cut)), weights_only=True)
    assert ck["epoch"] == 2 and ck["step"] == 4 and ck["optimizer"]["state"][0]["step"] == 4
    w.main(["--data-dir", data, "--run-dir", str(cut), "--epochs", "4", "--skip-eval", *SMALL])
    a = torch.load(w.model_path(str(full)), weights_only=True)["state"]
    b = torch.load(w.model_path(str(cut)), weights_only=True)["state"]
    worst = max(float((a[k] - b[k]).abs().max()) for k in a)
    final = torch.load(w.checkpoint_path(str(cut)), weights_only=True)
    print(f"resumed vs uninterrupted 4-epoch run: max parameter difference {worst:.2e}; resumed step {final['step']}")
    assert worst == 0.0 and final["step"] == 8
