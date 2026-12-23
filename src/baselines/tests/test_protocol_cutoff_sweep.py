# Cutoff-sweep protocol: hand-computed relative changes for a short-range and a long-range group.
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.experiments.protocols import schema
from baselines.experiments.protocols.cutoff_sweep import cutoff_sweep

M = "force_mae_meV_per_A"
CUTS = (3.0, 4.5, 6.0, 8.0)


def _entries(model, long_range, errs, cuts=CUTS):
    return [{"model": model, "long_range": long_range, "cutoff_A": c, "seed": s, "metrics": {M: e + d}} for c, e in zip(cuts, errs) for s, d in ((0, -1.0), (1, 1.0))]


# seed means: short_a 10, 8, 10, 12 (rises 20%); short_b flat; long err = 20 - 2c = 14, 11, 8, 4 (slope -2, change -10/14)
ENTRIES = _entries("short_a", False, [10, 8, 10, 12]) + _entries("short_b", False, [10, 10, 10, 10]) + _entries("long", True, [14, 11, 8, 4])


def test_per_model_and_group_values():
    r = cutoff_sweep(ENTRIES, ["e2d_nacl"])
    a, b, lg = (r.details["models"][k] for k in ("short_a", "short_b", "long"))
    assert a["relative_change"] == pytest.approx(0.2, rel=1e-12) and a["improves"] is False and a["monotone_decreasing"] is False
    assert b["relative_change"] == 0.0 and b["improves"] is False
    assert lg["slope_per_A"] == pytest.approx(-2.0, rel=1e-12) and lg["relative_change"] == pytest.approx(-10 / 14, rel=1e-12)
    assert lg["improves"] is True and lg["monotone_decreasing"] is True and lg["complete"] is True
    assert lg["mean_by_cutoff"]["4.5"] == 11.0
    m = r.metrics
    assert m["short_range"]["mean_relative_change"] == pytest.approx(0.1, rel=1e-12) and m["short_range"]["any_improve"] is False
    assert m["long_range"]["mean_relative_change"] == pytest.approx(-10 / 14, rel=1e-12) and m["long_range"]["all_improve"] is True
    assert r.model == "all" and r.seed is None


def test_missing_cutoff_is_reported_not_hidden(tmp_path):
    entries = _entries("long", True, [14, 11, 4], cuts=(3.0, 4.5, 8.0))
    r = cutoff_sweep(entries, ["e2d_nacl"])
    m = r.details["models"]["long"]
    assert m["missing_cutoffs_A"] == [6.0] and m["complete"] is False
    assert m["relative_change"] == pytest.approx(-10 / 14, rel=1e-12)
    (tmp_path / "metrics.json").write_text("{}")
    assert schema.read_result(schema.write_result(r, str(tmp_path))).protocol == "cutoff_sweep"


def test_mixed_range_flag_is_rejected():
    bad = _entries("m", True, [1, 1, 1, 1]) + _entries("m", False, [1, 1, 1, 1])
    with pytest.raises(ValueError, match="both"):
        cutoff_sweep(bad, ["x"])
