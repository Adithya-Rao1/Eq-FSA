# G3 stored evaluation: held-out frame selection, matching to the export, the leak guard, and stored versus calculator metrics through the gate (stub CACE, no CACE install needed).
from __future__ import annotations

import json
import sys
import types

import numpy as np
import pytest

ase = pytest.importorskip("ase")
from ase import Atoms  # noqa: E402
from ase.calculators.calculator import Calculator, all_changes  # noqa: E402
from ase.io import write  # noqa: E402

from baselines.export.extxyz import write_extxyz  # noqa: E402
from baselines.repro import cace_eval, gate  # noqa: E402
from baselines.repro.checks.rules import FAIL, PASS  # noqa: E402

RECIPE = cace_eval.RECIPES["dimer_CC"]


E0 = {1: -0.5, 6: -4417.07609365649, 8: -12516.880649933015}


def _frame(rng, i):
    atoms = Atoms("COH", positions=rng.uniform(0, 5, (3, 3)), cell=[30.0] * 3, pbc=True)
    atoms.info.update(inter_energy=-1.0 - 0.1 * i, energy=sum(E0[z] for z in atoms.numbers) - 1.0 - 0.1 * i, label="CC")
    atoms.set_array("forces", rng.normal(0, 0.1, (3, 3)))
    return atoms


def _tree(tmp_path, n_train=4, n_test=3, leak=False):
    rng = np.random.default_rng(0)
    train, test = [_frame(rng, i) for i in range(n_train)], [_frame(rng, 10 + i) for i in range(n_test)]
    if leak:
        test[0].positions[:] = train[0].positions
    root = tmp_path / "lrfit"
    (root / "fit-lode/lode-datasets").mkdir(parents=True)
    (root / "fit-lode/fit-lode-CC-r5").mkdir(parents=True)
    write(root / RECIPE["source"], test, format="extxyz")
    write(root / RECIPE["train_source"], train, format="extxyz")
    (root / RECIPE["checkpoint"]).write_bytes(b"checkpoint")
    export = tmp_path / "export"
    frames = lambda fs: [{"atomic_numbers": a.numbers, "positions": a.positions, "energy": a.info["energy"], "forces": a.arrays["forces"], "cell": a.cell[:], "pbc": [True] * 3} for a in fs]  # noqa: E731
    write_extxyz(str(export / "train.xyz"), frames(train))
    write_extxyz(str(export / "test.xyz"), frames(test))
    record = {"dataset": "e2a_dimers", "split": "e2a_dimers", "splits": {"train": {"file": "train.xyz", "n": n_train}, "val": {"file": "val.xyz", "n": 0}, "test": {"file": "test.xyz", "n": n_test}}}
    (export / "split.json").write_text(json.dumps(record))
    return root, export


def test_valid_indices_is_deterministic_disjoint_and_sized():
    a = cace_eval.valid_indices(5000, 0.1, 1)
    assert a == cace_eval.valid_indices(5000, 0.1, 1) and len(a) == 500 and a == sorted(set(a))
    assert a != cace_eval.valid_indices(5000, 0.1, 2)


def test_valid_indices_equals_the_cace_split():
    load_data = pytest.importorskip("cace.tasks.load_data", reason="the CACE code is not installed in this environment")
    items = list(range(777))
    assert sorted(load_data.random_train_valid_split(items, 0.1, 1)[1]) == cace_eval.valid_indices(777, 0.1, 1)


def test_frame_index_tolerates_text_rounding_and_separates_frames():
    rng = np.random.default_rng(1)
    a, b = _frame(rng, 0), _frame(rng, 1)
    index = cace_eval.FrameIndex([a, b], ["x", "y"])
    near = a.copy()
    near.positions += 4e-7
    assert index.find(near)[1] == "x" and index.find(b)[1] == "y"
    far = a.copy()
    far.positions[0, 0] += 1e-3
    assert index.find(far) is None


def test_held_out_frames_map_to_the_export_with_the_shipped_energy_key(tmp_path):
    root, export = _tree(tmp_path)
    source, frames, info = cace_eval.held_out_frames(RECIPE, str(root / RECIPE["source"]), str(root / RECIPE["train_source"]), str(export))
    assert len(source) == len(frames) == 3 and info["held_out_in_export_split"] == {"test": 3}
    assert [f.info["REF_energy"] for f in frames] == [a.info["inter_energy"] for a in source]
    assert np.allclose(frames[0].arrays["REF_forces"], cace_eval.source_forces(source[0]), atol=1e-6)


def test_a_held_out_frame_that_is_a_training_frame_is_rejected(tmp_path):
    root, export = _tree(tmp_path, leak=True)
    with pytest.raises(ValueError, match="training frames"):
        cace_eval.held_out_frames(RECIPE, str(root / RECIPE["source"]), str(root / RECIPE["train_source"]), str(export))


def test_a_frame_missing_from_the_export_is_rejected(tmp_path):
    root, export = _tree(tmp_path)
    (export / "test.xyz").write_text("")
    record = json.loads((export / "split.json").read_text())
    record["splits"]["test"]["n"] = 0
    (export / "split.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="missing from the export"):
        cace_eval.held_out_frames(RECIPE, str(root / RECIPE["source"]), str(root / RECIPE["train_source"]), str(export))


class _Calc(Calculator):
    implemented_properties = ["energy", "forces"]
    energy_shift = 0.004
    e0: dict | None = None

    def __init__(self, **kw):
        super().__init__()

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        residual = atoms.info["REF_energy"] - float(cace_eval.reference_energies([atoms], self.e0)[0]) + self.energy_shift
        self.results = {"energy": np.array([np.float32(residual)]), "forces": atoms.arrays["REF_forces"] + 0.01}


class _Task:
    truth: list = []
    e0: dict | None = None

    def __init__(self, atomic_energies=None, **kw):
        assert atomic_energies is None, "the reference energies must be added by cace_eval in float64"

    def __call__(self, frames, batch_size=1):
        rows = [next(t for t in self.truth if np.allclose(t[0], a.positions)) for a in frames]
        residual = np.array([e - cace_eval.reference_energies([a], self.e0)[0] + 0.004 for a, (_, _, e) in zip(frames, rows)], dtype=np.float32)
        return {"energy": residual, "forces": np.vstack([f + 0.01 for _, f, _ in rows])}


@pytest.fixture
def stub_cace(monkeypatch):
    pkg = types.ModuleType("cace")
    tasks, calculators = types.ModuleType("cace.tasks"), types.ModuleType("cace.calculators")
    tasks.EvaluateTask, calculators.CACECalculator = _Task, _Calc
    for name, mod in (("cace", pkg), ("cace.tasks", tasks), ("cace.calculators", calculators)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(cace_eval, "cace_metrics", lambda *a, **k: {"energy_mae_meV_per_atom": 1.0, "force_mae_meV_per_A": 2.0})
    monkeypatch.setattr(cace_eval, "provenance", lambda checksum, config: {"git_sha": "0" * 40, "git_dirty": False, "image_digest": None, "data_checksum": checksum, "config": config})
    monkeypatch.setenv("EQFSA_HOST_LABEL", "box")


def _run(tmp_path, recipe="dimer_CC"):
    from ase.io import read

    root, export = _tree(tmp_path)
    key = cace_eval.RECIPES[recipe]["energy_key"]
    _Task.truth = [(a.positions.copy(), cace_eval.source_forces(a), cace_eval.source_energy(a, key)) for a in read(root / RECIPE["source"], ":")]
    out, calc = tmp_path / "stored.json", tmp_path / "calc" / "metrics.json"
    assert cace_eval.main(["--recipe", recipe, "--lr-fit-dir", str(root), "--data-dir", str(export), "--out", str(out), "--calculator-out", str(calc)]) == 0
    return out, calc


def test_main_writes_stored_and_calculator_metrics_the_gate_accepts(tmp_path, stub_cace):
    out, calc = _run(tmp_path)
    stored = json.loads(out.read_text())
    assert stored["model"] == "cace_les" and stored["dataset"] == "e2a_dimers" and stored["test"]["n_structures"] == 3
    # the stub energies are float32 (the model output), so about 1e-4 meV of rounding is expected
    assert stored["test"]["energy_mae_meV_per_atom"] == pytest.approx(4.0 / 3, abs=1e-3)
    assert stored["test"]["energy_mae_meV"] == pytest.approx(4.0, abs=1e-3) and stored["test"]["force_mae_meV_per_A"] == pytest.approx(10.0)
    prov = stored["provenance"]
    assert prov["config"]["checkpoint_sha256"] and prov["config"]["path"] == "EvaluateTask" and prov["image_digest"] is None
    assert json.loads(calc.read_text())["provenance"]["config"]["path"] == "CACECalculator"
    report = gate.run_gate("G3", str(calc.parent), reference_metrics=str(out), allow_dirty=True)
    assert report["verdict"] == PASS


def test_reference_energies_are_added_in_float64(tmp_path, stub_cace, monkeypatch):
    # |E| near 3e4 eV: adding the reference energies in float32 would round each energy by up to 1 meV
    recipe = {**RECIPE, "energy_key": "energy", "e0": E0}
    monkeypatch.setitem(cace_eval.RECIPES, "dimer_CC", recipe)
    monkeypatch.setattr(_Task, "e0", E0, raising=False)
    monkeypatch.setattr(_Calc, "e0", E0, raising=False)
    out, calc = _run(tmp_path)
    assert json.loads(out.read_text())["test"]["energy_mae_meV"] == pytest.approx(4.0, abs=2e-3)
    assert json.loads(calc.read_text())["test"]["energy_mae_meV"] == pytest.approx(4.0, abs=2e-3)
    assert gate.run_gate("G3", str(calc.parent), reference_metrics=str(out), allow_dirty=True)["verdict"] == PASS


def test_a_calculator_path_that_disagrees_with_the_stored_evaluation_fails_the_gate(tmp_path, stub_cace, monkeypatch):
    monkeypatch.setattr(_Calc, "energy_shift", 0.005)
    out, calc = _run(tmp_path)
    assert gate.run_gate("G3", str(calc.parent), reference_metrics=str(out), allow_dirty=True)["verdict"] == FAIL


def test_missing_cace_code_stops_with_a_clear_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "cace", None)
    with pytest.raises(SystemExit, match="CACE code is not importable"):
        cace_eval.load_cace(None)
