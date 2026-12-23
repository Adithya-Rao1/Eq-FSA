from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from baselines.report import e2_tables as e2
from baselines.report import e4_tables as e4
from baselines.report import schema_reader as sr

MAES = [0.8, 1.0, 1.2, 1.4, 1.6]


def _rec(model, seed, mae, split="random", dataset="freesolv"):
    return sr.Record(experiment_id="E4", model=model, seed=seed, dataset=dataset, split=split,
                     metrics={"mae_kcal_per_mol": mae, "rmse_kcal_per_mol": 2 * mae, "mae_meV": 43.364 * mae, "rmse_meV": 86.728 * mae})


def _table(recs, dataset="freesolv", split="random", models=("mace", "gaff2", e4.GAFF_COLUMN)):
    spec = e4.e4_specs(((dataset, split),), models)[0]
    return e2.build_table(recs, spec)


def test_cells_are_hand_computed_per_split_and_other_splits_are_excluded():
    recs = [_rec("mace", s, m) for s, m in enumerate(MAES)] + [_rec("mace", s, 100.0, split="scaffold") for s in range(5)]
    cell = _table(recs).rows["mace"][0]
    assert cell.n == 5 and math.isclose(cell.mean, 1.2) and math.isclose(cell.std, statistics.stdev(MAES))
    assert e2.format_cell(cell) == "1.20 ± 0.32 (n=5)"


def test_rmse_columns_and_units_in_headers():
    recs = [_rec("mace", s, m) for s, m in enumerate(MAES)]
    table = _table(recs)
    assert math.isclose(table.rows["mace"][1].mean, 2.4) and math.isclose(table.rows["mace"][3].mean, 86.728 * 1.2)
    md = e2.to_markdown(table)
    assert "MAE (kcal/mol)" in md and "RMSE (meV)" in md and "freesolv / random split" in md


def test_missing_classical_rows_and_seeds_are_flagged():
    recs = [_rec("mace", s, 1.0) for s in range(5)] + [_rec("gaff2", s, 2.0) for s in (0, 1, 2)]
    table = _table(recs)
    assert "gaff2: MISSING seeds [3, 4]" in table.gaps and f"{e4.GAFF_COLUMN}: MISSING model (no runs)" in table.gaps
    assert "(n=3/5)" in e2.format_cell(table.rows["gaff2"][0])
    assert e2.format_cell(table.rows[e4.GAFF_COLUMN][0]) == "MISSING"


def test_gaff_column_keys_are_renamed():
    out = e4.gaff_column_record_metrics({"n_structures": 5, "gaff_mae_kcal_per_mol": 1.0, "gaff_rmse_meV": 3.0})
    assert out == {"mae_kcal_per_mol": 1.0, "rmse_meV": 3.0}


def test_default_specs_cover_every_dataset_and_split_kind():
    pairs = {(s.dataset, s.split) for s in e4.e4_specs()}
    assert {("freesolv", "random"), ("freesolv", "scaffold"), ("solvtum", "solvent"), ("solvtum", "solute"), ("combined", "random")} <= pairs


def test_write_e4_reports(tmp_path):
    out = e4.write_e4_reports([_rec("mace", 0, 1.0)], str(tmp_path))
    text = Path(out["markdown"]).read_text()
    assert text.count("### E4") == len(e4.E4_GROUPS) and "MISSING" in text and r"\begin{tabular}" in Path(out["latex"]).read_text()
