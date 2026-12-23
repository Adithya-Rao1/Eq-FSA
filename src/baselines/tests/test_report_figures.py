from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from baselines.report import figures as fig
from baselines.report import schema_reader as sr

X = [5.0, 8.0, 12.0, 15.0]


def _rec(model, seed, curve, ys, x=X, eid="E2a"):
    return sr.Record(experiment_id=eid, model=model, seed=seed, curves={curve: {"x": x, "y": ys}})


def test_series_mean_and_std_over_seeds_and_mismatched_grid_dropped():
    recs = [_rec("mace", 0, "binding_curve", [1.0] * 4), _rec("mace", 1, "binding_curve", [3.0] * 4),
            _rec("mace", 2, "binding_curve", [9.0] * 3, x=X[:3])]
    s = fig.curve_series(recs, "E2a", "binding_curve")["mace"]
    assert s.n == 2 and np.allclose(s.mean, 2.0) and np.allclose(s.std, np.sqrt(2.0))


def test_binding_curve_files_png_and_pdf_exist(tmp_path):
    recs = [_rec("mace", s, "binding_curve", [-0.1 * s - v for v in (0.5, 0.2, 0.05, 0.01)]) for s in range(3)]
    recs.append(_rec(fig.REFERENCE_MODEL, 0, "binding_curve", [-0.5, -0.2, -0.05, -0.01]))
    paths = fig.binding_curve_figure(recs, "E2a", str(tmp_path / "sub" / "e2a_binding"))
    assert [Path(p).suffix for p in paths] == [".png", ".pdf"]
    assert all(Path(p).stat().st_size > 1000 for p in paths) and Path(paths[1]).read_bytes()[:4] == b"%PDF"


def test_learning_and_cutoff_figures_with_missing_models(tmp_path):
    lc = [_rec("mace", s, "learning_curve", [100 / n for n in (10, 100, 1000)], x=[10, 100, 1000], eid="E2f") for s in range(2)]
    cs = [_rec("painn", s, "cutoff_sweep", [50, 30, 20, 15], x=[3, 4.5, 6, 8], eid="E2c") for s in range(2)]
    for paths in (fig.learning_curve_figure(lc, "E2f", str(tmp_path / "lc")), fig.cutoff_sweep_figure(cs, "E2c", str(tmp_path / "cs"))):
        assert all(Path(p).exists() for p in paths)


def test_no_records_still_produces_a_figure_marking_all_missing(tmp_path):
    assert all(Path(p).exists() for p in fig.binding_curve_figure([], "E2a", str(tmp_path / "empty")))
