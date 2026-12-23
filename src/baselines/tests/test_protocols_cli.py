# Protocol CLI end to end on tiny synthetic exports and run directories with a constant-energy stub calculator.
from __future__ import annotations

import json
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import numpy as np
import pytest

pytest.importorskip("ase")

from ase.calculators.calculator import Calculator, all_changes  # noqa: E402

from baselines.experiments.protocols import cli  # noqa: E402
from baselines.experiments.protocols.schema import read_result  # noqa: E402
from baselines.export.extxyz import write_extxyz  # noqa: E402

CALC = "baselines.tests.test_protocols_cli:stub_calculator"


class _Stub(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {"energy": -1.0, "forces": np.zeros((len(atoms), 3))}


def stub_calculator():
    return _Stub()


def _frame(z, pos, energy, tags=None):
    return {"atomic_numbers": z, "positions": np.array(pos, dtype=float), "energy": energy, "forces": np.full((len(z), 3), 0.1), "tags": tags}


def _export(tmp_path, frames, name="exp", extra=None):
    d = tmp_path / name
    write_extxyz(str(d / "test.xyz"), frames)
    record = {"dataset": f"ds_{name}", "split": "s", "splits": {"test": {"file": "test.xyz", "n": len(frames)}}, **(extra or {})}
    (d / "split.json").write_text(json.dumps(record))
    return d


def _run(tmp_path, export, name="run", seed=3, model="mace"):
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps({"model": model, "seed": seed, "dataset": "ds", "export_dir": str(export), "test": {"force_mae_meV_per_A": 1.0}}))
    return d


def _dimer_frames():
    return [_frame([1, 1], [[0, 0, 0], [x, 0, 0]], -1.0 + 0.1 / x, {"distance": str(x)}) for x in (5.0, 11.0, 12.0, 13.5, 15.0)]


def test_binding_curve_writes_valid_file_next_to_metrics(tmp_path, capsys):
    run = _run(tmp_path, _export(tmp_path, _dimer_frames()))
    assert cli.main(["binding_curve", "--run-dir", str(run), "--calculator", CALC, "--tag", "CC"]) == 0
    path = run / "protocol_binding_curve_CC.json"
    assert capsys.readouterr().out.strip() == str(path)
    res = read_result(str(path))
    assert res.model == "mace" and res.seed == 3 and res.dataset_ids == ["ds_exp"]
    assert res.metrics["n_test_region"] == 3


def test_out_file_name_sets_protocol_and_tag_and_rejects_other_names(tmp_path):
    run = _run(tmp_path, _export(tmp_path, _dimer_frames()))
    out = tmp_path / "res" / "protocol_binding_curve_AA.json"
    assert cli.main(["binding_curve", "--run-dir", str(run), "--calculator", CALC, "--out", str(out)]) == 0 and out.is_file()
    assert cli.main(["binding_curve", "--run-dir", str(run), "--calculator", CALC, "--out", str(tmp_path / "other.json")]) == 2


def test_missing_run_and_missing_metrics_are_nonzero_with_a_message(tmp_path, capsys):
    assert cli.main(["dipeptide", "--run-dir", str(tmp_path / "nope"), "--calculator", CALC]) == 2
    assert "does not exist" in capsys.readouterr().err
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main(["dipeptide", "--run-dir", str(empty), "--calculator", CALC]) == 2
    assert "pass --model and --data-dir" in capsys.readouterr().err


def test_missing_model_files_name_the_run(tmp_path, capsys):
    run = _run(tmp_path, _export(tmp_path, _dimer_frames()))
    assert cli.main(["binding_curve", "--run-dir", str(run)]) == 2
    assert f"cannot load a mace model from {run}" in capsys.readouterr().err


def test_binding_curve_rejects_export_without_distance_tag(tmp_path, capsys):
    run = _run(tmp_path, _export(tmp_path, [_frame([1, 1], [[0, 0, 0], [1, 0, 0]], -1.0)]))
    assert cli.main(["binding_curve", "--run-dir", str(run), "--calculator", CALC]) == 2
    assert "distance" in capsys.readouterr().err


def test_sn2_binding_curve_uses_six_atom_frames_only(tmp_path):
    def sn2(shift):
        return _frame([9, 6, 1, 1, 1, 53], [[-2 - shift, 0, 0], [0, 0, 0], [0, 1, 0], [0.8, -0.5, 0], [-0.8, -0.5, 0], [2.5, 0, 0]], -1.0 - shift)
    frames = [sn2(0.0), sn2(0.5), sn2(1.0), _frame([9, 53], [[0, 0, 0], [3, 0, 0]], -0.5)]
    run = _run(tmp_path, _export(tmp_path, frames))
    assert cli.main(["binding_curve", "--run-dir", str(run), "--coordinate", "sn2", "--calculator", CALC]) == 0
    assert read_result(str(run / "protocol_binding_curve.json")).metrics["n_test_region"] == 3


def test_sn2_generalization_carries_split_counts(tmp_path):
    frames = [_frame([9, 6, 1, 1, 1, 53], np.random.default_rng(i).normal(size=(6, 3)), -1.0) for i in range(2)] + [_frame([9, 53], [[0, 0, 0], [3, 0, 0]], -0.5)]
    run = _run(tmp_path, _export(tmp_path, frames, extra={"dissimilar_counts": {"train": 5, "test": 3}}))
    assert cli.main(["sn2_generalization", "--run-dir", str(run), "--calculator", CALC]) == 0
    res = read_result(str(run / "protocol_sn2_generalization.json"))
    assert res.details["subset_sizes"] == {"all": 3, "six_atom": 2, "fragment": 1} and res.details["split_counts"] == {"train": 5, "test": 3}


def test_dipeptide_needs_pair_tags_and_scores_the_test_pair(tmp_path, capsys):
    run = _run(tmp_path, _export(tmp_path, [_frame([1, 1], [[0, 0, 0], [1, 0, 0]], -1.0, {"pair": "glu-arg"})] * 2))
    assert cli.main(["dipeptide", "--run-dir", str(run), "--calculator", CALC]) == 0
    assert read_result(str(run / "protocol_dipeptide.json")).metrics["n_structures"] == 2
    bad = _run(tmp_path, _export(tmp_path, _dimer_frames(), "other"), "run2")
    assert cli.main(["dipeptide", "--run-dir", str(bad), "--calculator", CALC]) == 2
    assert "pair" in capsys.readouterr().err


def _lc_run(tmp_path, n, seed, mae):
    d = tmp_path / f"E2f__mace_water_train_fraction{n}_s{seed}"
    d.mkdir()
    (d / "metrics.json").write_text(json.dumps({"model": "mace", "seed": seed, "dataset": "e2f_water", "export_dir": "unused", "test": {"force_mae_meV_per_A": mae}}))
    (d / "train_fraction.json").write_text(json.dumps({"n_train": n}))
    return str(d)


def test_learning_curve_fit_and_single_size_error(tmp_path, capsys):
    runs = [_lc_run(tmp_path, n, s, 100.0 / n * (1 + 0.01 * s)) for n in (10, 100, 1000) for s in (0, 1)]
    out = tmp_path / "out" / "protocol_learning_curve_water.json"
    assert cli.main(["learning_curve", "--run-dir", *runs, "--out", str(out)]) == 0
    res = read_result(str(out))
    assert res.dataset_ids == ["e2f_water"] and abs(res.metrics["loglog_slope"] + 1.0) < 0.01 and res.metrics["n_sizes"] == 3
    assert cli.main(["learning_curve", "--run-dir", runs[0], runs[1], "--out", str(tmp_path / "o2")]) == 2
    assert "distinct training sizes" in capsys.readouterr().err
    assert cli.main(["learning_curve", "--run-dir", *runs]) == 2


def test_cutoff_sweep_groups_short_and_long_range_and_reports_missing_runs(tmp_path, capsys):
    runs = []
    for model, slope in (("mace", -5.0), ("mace_les", 0.0)):
        for c in (3.0, 4.5, 6.0, 8.0):
            d = tmp_path / f"E2k__{model}_random_charges_random_80_10_10_cutoff{c}_s0"
            d.mkdir()
            (d / "metrics.json").write_text(json.dumps({"model": model, "seed": 0, "dataset": "e2c_random_charges", "test": {"force_mae_meV_per_A": 50.0 + slope * c}}))
            runs.append(str(d))
    assert cli.main(["cutoff_sweep", "--run-dir", *runs, "--out", str(tmp_path / "o"), "--tag", "random_charges"]) == 0
    res = read_result(str(tmp_path / "o" / "protocol_cutoff_sweep_random_charges.json"))
    assert res.metrics["short_range"]["all_improve"] is True and res.metrics["long_range"]["any_improve"] is False
    assert cli.main(["cutoff_sweep", "--run-dir", *runs, str(tmp_path / "E2k__mace_x_cutoff3.0_s9"), "--out", str(tmp_path / "o")]) == 2
    assert "have no metrics.json" in capsys.readouterr().err


def test_every_protocol_has_a_subcommand_with_help():
    assert set(cli.RUNNERS) == {"binding_curve", "sn2_generalization", "dipeptide", "learning_curve", "cutoff_sweep"}
    for name in cli.RUNNERS:
        with pytest.raises(SystemExit) as e:
            cli.build_parser().parse_args([name, "--help"])
        assert e.value.code == 0


def test_nocharge_rows_load_their_backbone_but_keep_their_own_name(tmp_path, monkeypatch):
    from baselines.evaluation import run_eval

    seen = []

    def fake_build(model, record, run_dir, device):
        seen.append(model)
        raise RuntimeError("stop after the name check")

    monkeypatch.setattr(run_eval, "build_calculator", fake_build)
    run = _run(tmp_path, _export(tmp_path, _dimer_frames()), model="schnet_nocharge")
    assert cli.main(["binding_curve", "--run-dir", str(run)]) == 2
    assert seen == ["schnet"]
