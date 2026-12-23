# Report CLI on tiny synthetic result trees: protocol files from the real writers, solvation-head metrics.json, and a bad file.
from __future__ import annotations

import json
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))


from baselines.experiments.protocols import schema
from baselines.experiments.protocols.cutoff_sweep import cutoff_sweep
from baselines.experiments.protocols.learning_curve import learning_curve
from baselines.report import cli

F = "force_mae_meV_per_A"


def _head(root, run, model, seed, dataset, kind, mae, gaff=None):
    d = Path(root) / run
    d.mkdir(parents=True)
    out = {"model": model, "dataset": dataset, "split_kind": kind, "seed": seed, "test": {"mae_kcal_per_mol": mae, "rmse_kcal_per_mol": 2 * mae, "mae_meV": 43.0 * mae, "rmse_meV": 86.0 * mae}}
    if gaff:
        out["gaff_column_test"] = {"n_structures": 5, "gaff_mae_kcal_per_mol": gaff, "gaff_rmse_kcal_per_mol": 2 * gaff, "gaff_mae_meV": 43.0 * gaff, "gaff_rmse_meV": 86.0 * gaff}
    (d / "metrics.json").write_text(json.dumps(out))


def _e2_tree(root):
    runs = [{"n_train": n, "seed": s, "metrics": {F: 100.0 / n}} for n in (10, 100) for s in (0, 1)]
    schema.write_result(learning_curve(runs, "mace", ["water"]), str(Path(root) / "E2f__mace_water_random_80_10_10"), "water")
    entries = [{"model": "mace", "long_range": False, "cutoff_A": c, "seed": 0, "metrics": {F: 50.0 - c}} for c in (3.0, 4.5, 6.0, 8.0)]
    schema.write_result(cutoff_sweep(entries, ["random_charges"]), str(Path(root) / "E2c__all_random_charges"), "random_charges")


def test_e2_tables_and_figures_from_protocol_files(tmp_path, capsys):
    _e2_tree(tmp_path / "runs")
    assert cli.main(["e2-tables", "--results-root", str(tmp_path / "runs"), "--out", str(tmp_path / "t")]) == 0
    assert "2 records; 0 problems" in capsys.readouterr().out
    md = (tmp_path / "t" / "e2_tables.md").read_text()
    assert "E2f" in md and "MISSING" in md
    assert cli.main(["figures", "--results-root", str(tmp_path / "runs"), "--out", str(tmp_path / "f")]) == 0
    names = sorted(p.name for p in (tmp_path / "f").iterdir())
    assert names == ["cutoff_sweep_E2c_random_charges.pdf", "cutoff_sweep_E2c_random_charges.png", "learning_curve_E2f_water.pdf", "learning_curve_E2f_water.png"]


def test_e4_records_strip_prefix_add_gaff_column_and_skip_other_metrics(tmp_path, capsys):
    root = tmp_path / "runs"
    for s, mae in enumerate((1.0, 1.2)):
        _head(root, f"E4__solvation_schnet_freesolv_random_s{s}", "solvation_schnet", s, "freesolv", "random", mae, gaff=2.0)
    _head(root, "E1__mace_rmd17_s0", "mace", 0, "rmd17", "split0", 5.0)
    (root / "E1__mace_rmd17_s0" / "metrics.json").write_text(json.dumps({"model": "mace", "test": {"force_mae_meV_per_A": 1.0}}))
    records, skipped = cli.build_e4_records(str(root))
    assert skipped == [] and sorted((r.model, r.seed) for r in records) == [("gaff_column", 0), ("gaff_column", 1), ("schnet", 0), ("schnet", 1)]
    gaff = next(r for r in records if r.model == "gaff_column")
    assert gaff.metrics["mae_kcal_per_mol"] == 2.0 and gaff.experiment_id == "E4"
    assert cli.main(["e4-tables", "--results-root", str(root), "--out", str(tmp_path / "e4")]) == 0
    assert "4 records; 0 problems" in capsys.readouterr().out
    md = (tmp_path / "e4" / "e4_tables.md").read_text()
    assert "freesolv / random" in md and "1.10 ± 0.14 (n=2/5)" in md


def test_unreadable_and_missing_inputs(tmp_path, capsys):
    root = tmp_path / "runs"
    (root / "E2c__x").mkdir(parents=True)
    (root / "E2c__x" / "protocol_dipeptide.json").write_text("{not json")
    assert cli.main(["e2-tables", "--results-root", str(root), "--out", str(tmp_path / "o")]) == 0
    assert "1 problems" in capsys.readouterr().out
    assert cli.main(["e2-tables", "--results-root", str(root), "--out", str(tmp_path / "o"), "--strict"]) == 1
    assert cli.main(["e2-tables", "--results-root", str(tmp_path / "absent"), "--out", str(tmp_path / "o")]) == 2


def test_figure_jobs_only_for_curves_that_exist():
    assert cli.figure_jobs([]) == []
