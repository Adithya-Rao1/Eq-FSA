from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from baselines.report import e2_tables as e2
from baselines.report import schema_reader as sr

FORCES = [10.0, 12.0, 14.0, 16.0, 18.0]


def _rec(model, seed, metrics, eid="E2b", curves=None, **kw):
    return sr.Record(experiment_id=eid, model=model, seed=seed, metrics=metrics, curves=curves or {}, **kw)


def _spec(models=("mace", "schnet")):
    return e2.TableSpec("E2b", "t", e2.E2_SPECS["E2b"].columns, models)


def test_cell_is_hand_computed_mean_and_sample_std_over_five_seeds():
    recs = [_rec("mace", s, {e2.FORCE: f}) for s, f in enumerate(FORCES)]
    table = e2.build_table(recs, _spec(("mace",)))
    cell = table.rows["mace"][1]
    assert cell.n == 5 and cell.mean == 14.0 and math.isclose(cell.std, math.sqrt(10.0))
    assert e2.format_cell(cell) == "14.00 ± 3.16 (n=5)"
    assert not [g for g in table.gaps if "MISSING seeds" in g]


def test_missing_seed_is_flagged_and_n_shows_k_of_expected():
    recs = [_rec("mace", s, {e2.FORCE: f}) for s, f in enumerate(FORCES) if s != 3]
    table = e2.build_table(recs, _spec(("mace",)))
    cell = table.rows["mace"][1]
    assert cell.n == 4 and math.isclose(cell.mean, statistics.fmean([10, 12, 14, 18]))
    assert "(n=4/5)" in e2.format_cell(cell)
    assert "mace: MISSING seeds [3]" in table.gaps


def test_missing_model_row_is_flagged_and_rendered_missing():
    table = e2.build_table([_rec("mace", 0, {e2.FORCE: 1.0})], _spec())
    assert "schnet: MISSING model (no runs)" in table.gaps
    md = e2.to_markdown(table)
    schnet_line = next(l for l in md.splitlines() if l.startswith("| SchNet"))
    assert schnet_line.count("MISSING") == len(table.spec.columns)
    assert "- schnet: MISSING model (no runs)" in md


def test_unexpected_model_is_not_dropped_and_metric_gap_is_named():
    recs = [_rec("extra", s, {e2.FORCE: 1.0}) for s in range(5)] + [_rec("mace", s, {e2.FORCE: 2.0}) for s in range(5)]
    table = e2.build_table(recs, _spec(("mace",)))
    assert "extra" in table.rows
    assert any("mace: metric energy_mae_meV_per_atom MISSING for seeds [0, 1, 2, 3, 4]" == g for g in table.gaps)
    assert table.rows["mace"][0].n == 0


def test_units_in_markdown_and_latex_headers():
    table = e2.build_table([_rec("mace", 0, {e2.FORCE: 1.0})], _spec(("mace",)))
    md, tex = e2.to_markdown(table), e2.to_latex(table)
    assert "force MAE, six-atom frames (meV/Å)" in md and "energy MAE, fragments (meV/atom)" in md
    assert r"\begin{tabular}{lrrrrrr}" in tex and r"meV/\AA{}" in tex and r"\textbf{MISSING}" in tex and r"$\pm$" not in tex


def test_latex_cell_has_pm_and_n():
    recs = [_rec("mace", s, {e2.FORCE: f}) for s, f in enumerate(FORCES)]
    assert r"14.00 $\pm$ 3.16 (n=5)" in e2.to_latex(e2.build_table(recs, _spec(("mace",))))


def test_learning_curve_slope_is_computed_from_curve_when_metric_absent():
    curve = {"x": [100, 1000, 10000], "y": [100.0, 10.0, 1.0]}
    assert math.isclose(e2.learning_curve_slope(curve), -1.0)
    table = e2.build_table([_rec("mace", 0, {}, "E2f", {"learning_curve": curve})], e2.TableSpec("E2f", "t", e2.E2_SPECS["E2f"].columns, ("mace",), seeds=(0,)))
    assert math.isclose(table.rows["mace"][2].mean, -1.0)


def test_cutoff_sweep_columns_cover_all_cutoffs():
    keys = [c.key for c in e2.E2_SPECS["E2c"].columns]
    assert [k for k in keys if "cutoff" in k] == [f"force_mae_meV_per_A_cutoff_{c}" for c in ("3", "4.5", "6", "8")]


def test_write_e2_reports_writes_markdown_and_latex(tmp_path):
    out = e2.write_e2_reports([_rec("mace", 0, {e2.FORCE: 1.0})], str(tmp_path))
    assert Path(out["markdown"]).read_text().count("### E2") == 7 and Path(out["latex"]).read_text().count(r"\begin{tabular}") == 7 and out["gaps"] > 0


def test_reader_parses_protocol_json_and_reports_bad_files(tmp_path):
    good = {"schema_version": "1", "protocol": "p", "experiment_id": "E2a", "model": "mace", "dataset": "dimers", "seed": 2, "split": "fixed",
            "metrics": {"force_mae_meV_per_A": 3.5, "bad": float("nan"), "flag": True}, "curves": {"binding_curve": {"x": [1], "y": [2]}}}
    (tmp_path / "a.json").write_text(json.dumps(good))
    (tmp_path / "b.json").write_text(json.dumps({"experiment_id": "E2a", "model": "mace"}))
    (tmp_path / "c.json").write_text("{")
    (tmp_path / "plain_metrics.json").write_text(json.dumps({"test": {"force_mae_meV_per_A": 1.0}}))
    recs, problems = sr.read_records(str(tmp_path))
    assert len(recs) == 1 and recs[0].metrics == {"force_mae_meV_per_A": 3.5} and recs[0].seed == 2 and recs[0].curves["binding_curve"]["y"] == [2]
    assert len(problems) == 2 and any("missing keys" in p for p in problems) and any("unreadable" in p for p in problems)


def test_record_from_metrics_json_handles_nested_and_flat(tmp_path):
    (tmp_path / "ml.json").write_text(json.dumps({"model": "x", "test": {"force_mae_meV_per_A": 7.0}, "val": None}))
    (tmp_path / "cl.json").write_text(json.dumps({"force_mae_meV_per_A": 9.0, "all_skipped": False}))
    assert sr.record_from_metrics_json(str(tmp_path / "ml.json"), "E2g", "mace", 1).metrics == {"force_mae_meV_per_A": 7.0}
    assert sr.record_from_metrics_json(str(tmp_path / "cl.json"), "E2g", "gaff2", 1).metrics == {"force_mae_meV_per_A": 9.0}
