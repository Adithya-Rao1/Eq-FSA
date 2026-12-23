# Learning-curve protocol: exact power-law data with a known log-log slope, plus the sweep plan.
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.experiments.protocols import schema
from baselines.experiments.protocols.learning_curve import learning_curve, sweep_plan

M = "force_mae_meV_per_A"
# seed means 8, 4, 2 at n = 100, 200, 400 -> error = 800 / n, log-log slope exactly -1, intercept ln 800
RUNS = [{"n_train": n, "seed": s, "metrics": {M: v}} for n, vals in ((100, (7.0, 9.0)), (200, (3.0, 5.0)), (400, (1.5, 2.5))) for s, v in enumerate(vals)]


def test_fit_matches_hand_values():
    import math

    r = learning_curve(RUNS, "mace", ["water"])
    assert r.metrics["loglog_slope"] == pytest.approx(-1.0, rel=1e-12)
    assert r.metrics["loglog_intercept"] == pytest.approx(math.log(800.0), rel=1e-12)
    assert r.metrics["loglog_r2"] == pytest.approx(1.0, rel=1e-12)
    pts = r.details["points"]
    assert [p["n_train"] for p in pts] == [100, 200, 400] and [p["mean"] for p in pts] == [8.0, 4.0, 2.0]
    assert pts[0]["std"] == pytest.approx(2 ** 0.5, rel=1e-12) and pts[0]["values"] == [7.0, 9.0]
    assert r.seed is None


def test_one_size_is_rejected_and_json_round_trips(tmp_path):
    with pytest.raises(ValueError, match="distinct"):
        learning_curve(RUNS[:2], "mace", ["water"])
    (tmp_path / "metrics.json").write_text("{}")
    assert schema.read_result(schema.write_result(learning_curve(RUNS, "mace", ["water"]), str(tmp_path))).protocol == "learning_curve"


def test_sweep_plan():
    plan = sweep_plan([200, 100, 100], [0, 1], 400)
    assert plan == [{"n_train": 100, "seed": 0, "fraction": 0.25}, {"n_train": 100, "seed": 1, "fraction": 0.25},
                    {"n_train": 200, "seed": 0, "fraction": 0.5}, {"n_train": 200, "seed": 1, "fraction": 0.5}]
    with pytest.raises(ValueError):
        sweep_plan([500], [0], 400)
