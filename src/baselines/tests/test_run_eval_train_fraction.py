# train_fraction.json of a run directory lands in the provenance config of metrics.json; runs without it are unchanged.
from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("ase")

from ase.calculators.calculator import Calculator, all_changes  # noqa: E402

from baselines.evaluation import run_eval  # noqa: E402
from baselines.export.extxyz import write_extxyz  # noqa: E402

FRACTION = {"train_fraction": 0.25, "seed": 3, "n_train": 2, "n_train_source": 8}


class Zero(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {"energy": 0.0, "forces": np.zeros((len(atoms), 3))}


def _export(tmp_path):
    g = np.random.default_rng(0)
    rec = {"dataset": "rmd17:x", "split": "s", "species": ["C", "H"], "splits": {}}
    for name, n in (("train", 3), ("val", 2), ("test", 4)):
        rows = [{"atomic_numbers": [6, 1], "positions": g.normal(size=(2, 3)), "energy": -1.0, "forces": g.normal(size=(2, 3))} for _ in range(n)]
        write_extxyz(str(tmp_path / f"{name}.xyz"), rows)
        rec["splits"][name] = {"file": f"{name}.xyz", "n": n}
    (tmp_path / "split.json").write_text(json.dumps(rec))


def _run(tmp_path, monkeypatch, fraction):
    _export(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    if fraction is not None:
        (run_dir / "train_fraction.json").write_text(json.dumps(fraction))
    monkeypatch.setattr(run_eval, "build_calculator", lambda *a: Zero())
    out = run_dir / "metrics.json"
    run_eval.evaluate_run("mace", str(tmp_path), str(run_dir), "cpu", seed=1, out_path=str(out))
    return json.loads(out.read_text())


def test_train_fraction_is_copied_into_the_provenance_config(tmp_path, monkeypatch):
    config = _run(tmp_path, monkeypatch, FRACTION)["provenance"]["config"]
    assert config["train_fraction"] == FRACTION
    assert config["model"] == "mace" and config["seed"] == 1


def test_runs_without_the_file_have_no_train_fraction_key(tmp_path, monkeypatch):
    assert "train_fraction" not in _run(tmp_path, monkeypatch, None)["provenance"]["config"]


def test_read_train_fraction_returns_none_without_the_file(tmp_path):
    assert run_eval.read_train_fraction(str(tmp_path)) is None
    (tmp_path / "train_fraction.json").write_text(json.dumps(FRACTION))
    assert run_eval.read_train_fraction(str(tmp_path)) == FRACTION
