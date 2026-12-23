# Report reader on result files written by the real protocol modules through schema.write_result, in registry-style run directories.
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import numpy as np
import pytest

from baselines.experiments.protocols import schema
from baselines.experiments.protocols.binding_curve import binding_curve
from baselines.experiments.protocols.common import frames_from_arrays
from baselines.experiments.protocols.cutoff_sweep import cutoff_sweep
from baselines.experiments.protocols.dipeptide import dipeptide_test
from baselines.experiments.protocols.learning_curve import learning_curve
from baselines.experiments.protocols.sn2_generalization import sn2_generalization
from baselines.report import e2_tables as e2
from baselines.report import figures as fig
from baselines.report import schema_reader as sr

F = "force_mae_meV_per_A"


def _scan_frames(coord, ref_e):
    pos = [np.array([[0.0, 0, 0], [c, 0, 0]]) for c in coord]
    forces = [np.array([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]])] * len(coord)
    return frames_from_arrays([np.array([1, 1])] * len(coord), pos, ref_e, forces, cell=30.0), forces


def _write(root, run, result, tag=None):
    return schema.write_result(result, str(Path(root) / run), tag)


def _binding(root, seed):
    coord, ref = np.array([10.0, 12.0, 13.0, 15.0]), np.array([-1.0, -0.5, -0.25, -0.125])
    frames, forces = _scan_frames(coord, ref)
    pred = ref + np.array([0.0, 0.25, 0.0, 0.125]) * (seed + 1)
    return _write(root, f"E2a__mace_dimer_CC_fixed_train_test_s{seed}", binding_curve(frames, pred, forces, coord, "mace", seed, ["dimer_CC"]))


def test_experiment_id_comes_from_the_nearest_run_directory(tmp_path):
    path = tmp_path / "E2a__mace_dimer_CC_s0" / "nested" / "protocol_binding_curve.json"
    path.parent.mkdir(parents=True)
    assert sr.experiment_id_from_path(str(path)) == "E2a"
    with pytest.raises(ValueError, match="no ancestor"):
        sr.experiment_id_from_path(str(tmp_path / "plain" / "x.json"))


def test_binding_curve_file_gives_metrics_curves_and_reference(tmp_path):
    _binding(tmp_path, 0)
    (rec,), problems = sr.read_records(str(tmp_path))
    assert not problems and rec.experiment_id == "E2a" and rec.model == "mace" and rec.seed == 0 and rec.dataset == "dimer_CC"
    assert rec.metrics["energy_mae_meV"] == pytest.approx(125.0) and rec.metrics[sr.TAIL_KEY] == rec.metrics["energy_mae_meV"]
    assert rec.metrics["asymptote_error_meV_tail"] == pytest.approx(-125.0)
    assert rec.curves["binding_curve"]["x"] == [10.0, 12.0, 13.0, 15.0] and rec.curves["binding_curve_reference"]["y"] == [-1.0, -0.5, -0.25, -0.125]


def test_e2a_table_and_binding_figure_from_protocol_files(tmp_path):
    for seed in range(3):
        _binding(tmp_path, seed)
    records, problems = sr.read_records(str(tmp_path))
    assert not problems
    spec = e2.TableSpec("E2a", "t", e2.E2_SPECS["E2a"].columns, ("mace",), seeds=(0, 1, 2))
    cell = e2.build_table(records, spec).rows["mace"][2]
    assert cell.n == 3 and cell.mean == pytest.approx(np.mean([125.0, 250.0, 375.0]))  # binding_tail_mae_meV, test-region energy MAE
    series = fig.curve_series(records, "E2a", "binding_curve")
    assert set(series) == {"mace", fig.REFERENCE_MODEL} and series["mace"].n == 3
    assert all(Path(p).exists() for p in fig.binding_curve_figure(records, "E2a", str(tmp_path / "out" / "e2a")))


def test_sn2_blocks_become_six_atom_and_fragment_columns(tmp_path):
    sizes = [6, 6, 2]
    frames = frames_from_arrays([np.ones(k, dtype=int) for k in sizes], [np.zeros((k, 3)) for k in sizes], np.zeros(3), [np.zeros((k, 3)) for k in sizes])
    pred_f = [np.full((k, 3), 0.1) for k in sizes]
    _write(tmp_path, "E2b__schnet_sn2_dissimilar_s2", sn2_generalization(frames, np.array([0.6, 0.6, 0.2]), pred_f, "schnet", 2, ["sn2"]))
    (rec,), _ = sr.read_records(str(tmp_path))
    assert rec.metrics[f"{e2.FORCE}_six_atom"] == pytest.approx(100.0) and rec.metrics[f"{e2.ENERGY}_fragment"] == pytest.approx(100.0)
    assert rec.metrics[e2.ENERGY] == pytest.approx((100.0 + 100.0 + 100.0) / 3)
    table = e2.build_table([rec], e2.TableSpec("E2b", "t", e2.E2_SPECS["E2b"].columns, ("schnet",), seeds=(2,)))
    assert all(c.n == 1 for c in table.rows["schnet"]) and not table.gaps


def test_dipeptide_file_matches_the_e2_table_keys(tmp_path):
    sizes = [3, 4]
    frames = frames_from_arrays([np.ones(k, dtype=int) for k in sizes], [np.zeros((k, 3)) for k in sizes], np.zeros(2), [np.zeros((k, 3)) for k in sizes])
    res = dipeptide_test(frames, np.array([0.3, -0.4]), [np.zeros((k, 3)) for k in sizes], ["glu-arg"] * 2, "mace", 0, ["spice_dipeptides"])
    _write(tmp_path, "E2g__mace_dipeptides_glu_arg_test_s0", res)
    (rec,), _ = sr.read_records(str(tmp_path))
    assert {e2.ENERGY, e2.FORCE} <= set(rec.metrics)
    assert e2.build_table([rec], e2.TableSpec("E2g", "t", e2.E2_SPECS["E2g"].columns, ("mace",), seeds=(0,))).rows["mace"][0].n == 1


def test_learning_curve_file_fills_slope_column_with_its_seed_count(tmp_path):
    runs = [{"n_train": n, "seed": s, "metrics": {F: 100.0 / n * (1 + 0.1 * s)}} for n in (10, 100, 1000) for s in range(3)]
    res = learning_curve(runs, "mace", ["water"])
    _write(tmp_path, "E2f__mace_water_random_80_10_10_train_fraction1.0_s0", res)
    (rec,), _ = sr.read_records(str(tmp_path))
    assert rec.seed is None and rec.n_seeds == 3 and rec.metrics[sr.SLOPE_KEY] == pytest.approx(-1.0) and rec.curves["learning_curve"]["x"] == [10, 100, 1000]
    table = e2.build_table([rec], e2.TableSpec("E2f", "t", e2.E2_SPECS["E2f"].columns, ("mace",)))
    cell = table.rows["mace"][2]
    assert cell.n == 3 and cell.mean == pytest.approx(-1.0) and "(n=3/5)" in e2.format_cell(cell, 3)
    assert not any("MISSING seeds" in g for g in table.gaps) and "MISSING model" not in " ".join(table.gaps)


def test_cutoff_sweep_with_null_seed_fills_the_cutoff_columns_of_the_dataset_table(tmp_path):
    cuts = (3.0, 4.5, 6.0, 8.0)
    entries = [{"model": m, "long_range": m == "mace_les", "cutoff_A": c, "seed": s, "metrics": {F: 20.0 - c + d}}
               for m in ("mace", "mace_les") for c in cuts for s, d in ((0, -1.0), (1, 1.0))]
    res = cutoff_sweep(entries, ["random_charges_random_80_10_10"])
    assert res.seed is None and res.model == "all"
    _write(tmp_path, "E2k__all_random_charges_random_80_10_10_s0", res)
    records, problems = sr.read_records(str(tmp_path))
    assert not problems and {r.model for r in records} == {"mace", "mace_les"} and all(r.seed is None and r.experiment_id == "E2c" for r in records)
    table = e2.build_table(records, e2.TableSpec("E2c", "t", e2.E2_SPECS["E2c"].columns, ("mace", "mace_les", "schnet"), seeds=(0, 1)))
    cell = table.rows["mace"][2]  # cutoff 3: values 16 and 18 from the two seeds, not invented seeds
    assert cell.n == 2 and cell.mean == pytest.approx(17.0) and cell.std == pytest.approx(math.sqrt(2.0))
    assert table.rows["schnet"][2].n == 0 and "schnet: MISSING model (no runs)" in table.gaps
    assert table.rows["mace"][0].n == 0 and "mace: metric energy_mae_meV_per_atom MISSING (pooled record only)" in table.gaps
    series = fig.curve_series(records, "E2c", "cutoff_sweep")
    assert list(series["mace"].x) == list(cuts) and series["mace"].n == 2


def test_bad_and_foreign_files_are_reported_or_ignored(tmp_path):
    run = tmp_path / "E2g__mace_x_s0"
    run.mkdir()
    (run / "protocol_dipeptide.json").write_text(json.dumps({"experiment_id": "E2g", "model": "mace"}))
    (run / "protocol_dipeptide_b.json").write_text("{")
    (run / "metrics.json").write_text(json.dumps({"test": {F: 1.0}}))
    records, problems = sr.read_records(str(tmp_path))
    assert records == [] and len(problems) == 2
    assert sr.record_from_metrics_json(str(run / "metrics.json"), "E2g", "mace", 0).metrics == {F: 1.0}


def test_file_outside_a_run_directory_is_a_problem(tmp_path):
    res = schema.make_result("dipeptide", "mace", 0, ["d"], "test", {"force_mae_meV_per_A": 1.0})
    schema.write_result(res, str(tmp_path / "plain"))
    records, problems = sr.read_records(str(tmp_path))
    assert records == [] and "no ancestor directory" in problems[0]
