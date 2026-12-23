from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("ase")
torch = pytest.importorskip("torch")

from ase import Atoms  # noqa: E402
from ase.calculators.calculator import all_changes  # noqa: E402

from baselines.evaluation import evaluate as ev  # noqa: E402
from baselines.export import export_splits as es  # noqa: E402
from baselines.export.extxyz import CHARGE_KEY, ENERGY_KEY, format_frame, frame_charge, read_extxyz, write_extxyz  # noqa: E402
from baselines.tests.test_evaluate import OffsetCalc  # noqa: E402
from baselines.tests.test_export import FakeDataset  # noqa: E402


def _frame(x0, charge=None):
    pos = np.zeros((3, 3))
    pos[:, 0] = [x0, x0 + 1.0, x0 + 2.0]
    return {"atomic_numbers": [47, 47, 47], "positions": pos, "energy": float(x0), "charge": charge}


def test_frames_without_charge_keep_the_old_header_and_default_to_zero(tmp_path):
    assert CHARGE_KEY not in format_frame([1], np.zeros((1, 3)), 0.0)
    path = tmp_path / "a.xyz"
    write_extxyz(str(path), [_frame(0.0)])
    atoms = read_extxyz(str(path))[0]
    assert CHARGE_KEY not in atoms.info
    assert frame_charge(atoms) == 0.0


@pytest.mark.parametrize("charge", [1.0, -1.0, 0.0, 2.0, -0.5])
def test_charge_round_trips(tmp_path, charge):
    path = tmp_path / "a.xyz"
    write_extxyz(str(path), [_frame(0.0, charge)])
    assert frame_charge(read_extxyz(str(path))[0]) == charge


def test_export_carries_the_dataset_charge_and_records_the_states(tmp_path, monkeypatch):
    ds = {k: FakeDataset(n, seed=i) for i, (k, n) in enumerate((("train", 4), ("val", 2), ("test", 3)))}
    for name, d in ds.items():
        for j, item in enumerate(d.items):
            item["charge"] = torch.tensor(float(1 - 2 * (j % 2)))
    monkeypatch.setattr(es, "load_splits", lambda dataset, split, root: (ds["train"], ds["val"], ds["test"]))
    rec = es.export_splits("x", "s", "root", str(tmp_path))
    assert rec["charge_states"] == [-1.0, 1.0]
    assert [frame_charge(a) for a in read_extxyz(str(tmp_path / "train.xyz"))] == [1.0, -1.0, 1.0, -1.0]


def test_export_without_charge_has_no_charge_record(tmp_path, monkeypatch):
    ds = [FakeDataset(n, seed=i) for i, n in enumerate((4, 2, 3))]
    monkeypatch.setattr(es, "load_splits", lambda dataset, split, root: tuple(ds))
    rec = es.export_splits("x", "s", "root", str(tmp_path))
    assert "charge_states" not in rec
    assert all(CHARGE_KEY not in a.info for a in read_extxyz(str(tmp_path / "test.xyz")))


class ChargeAwareCalc(OffsetCalc):
    # Energy error is 0.01 eV per unit of the charge the evaluator hands to the calculator.
    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results["energy"] += 0.01 * frame_charge(atoms)


def test_evaluation_passes_the_charge_to_the_calculator_and_breaks_errors_down(tmp_path):
    frames = [_frame(float(i), charge=float(i % 2 * 2 - 1)) for i in range(4)]
    path = tmp_path / "t.xyz"
    write_extxyz(str(path), frames)
    truth = {round(float(i), 6): (float(i), np.zeros((3, 3))) for i in range(4)}
    metrics = ev.evaluate_file(ChargeAwareCalc(truth), str(path))
    assert metrics["energy_mae_meV_by_charge"] == pytest.approx({"-1": 10.0, "+1": 10.0}, abs=1e-9)
    assert metrics["energy_mae_meV"] == pytest.approx(10.0, abs=1e-9)


def test_evaluation_without_charge_has_no_charge_breakdown(tmp_path):
    path = tmp_path / "t.xyz"
    write_extxyz(str(path), [_frame(0.0), _frame(1.0)])
    truth = {0.0: (0.0, np.zeros((3, 3))), 1.0: (1.0, np.zeros((3, 3)))}
    assert "energy_mae_meV_by_charge" not in ev.evaluate_file(OffsetCalc(truth), str(path))
    assert ENERGY_KEY in read_extxyz(str(path))[0].info


def test_force_error_is_broken_down_by_charge_with_atom_weighting():
    def frame(n, charge):
        atoms = Atoms("H" * n, positions=np.zeros((n, 3)))
        atoms.info[ENERGY_KEY], atoms.info[CHARGE_KEY] = 0.0, charge
        atoms.arrays["REF_forces"] = np.zeros((n, 3))
        return atoms

    frames = [frame(3, -1.0), frame(2, 1.0), frame(2, 1.0)]
    forces = [np.full((3, 3), 0.01), np.full((2, 3), 0.03), np.full((2, 3), 0.05)]
    out = ev.score(frames, np.zeros(3), forces)
    assert out["force_mae_meV_per_A_by_charge"] == pytest.approx({"-1": 10.0, "+1": 40.0}, abs=1e-9)
    assert out["force_mae_meV_per_A"] == pytest.approx((9 * 10.0 + 12 * 40.0) / 21, abs=1e-9)
    assert "force_mae_meV_per_A_by_charge" not in ev.score([frame(2, 0.0)], np.zeros(1), [np.zeros((2, 3))])
