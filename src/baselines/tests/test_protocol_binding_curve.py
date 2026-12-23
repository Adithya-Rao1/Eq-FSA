# Binding-curve protocol against a hand-computed 4-frame scan (see the arithmetic in the comments).
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import numpy as np
import pytest

from baselines.experiments.protocols import schema
from baselines.experiments.protocols.binding_curve import BindingCurveConfig, binding_curve, force_range, sn2_reaction_coordinate
from baselines.experiments.protocols.common import frames_from_arrays

COORD = np.array([10.0, 12.0, 13.0, 15.0])
REF_E = np.array([-1.0, -0.5, -0.25, -0.125])
PRED_E = np.array([-2.0, -0.25, -0.25, 0.0])  # frame 0 is outside the test range (error 1 eV) and must not count
REF_FMAX = np.array([1.0, 0.5, 0.25, 0.125])
PRED_FMAX = np.array([1.0, 0.5, 0.375, 0.0])


def _forces(fmax):
    return [np.array([[f, 0.0, 0.0], [-f, 0.0, 0.0]]) for f in fmax]


def _frames():
    pos = [np.array([[0.0, 0, 0], [c, 0, 0]]) for c in COORD]
    return frames_from_arrays([np.array([1, 1])] * 4, pos, REF_E, _forces(REF_FMAX), cell=30.0)


def _run(**kw):
    return binding_curve(_frames(), PRED_E, _forces(PRED_FMAX), COORD, "mace", 1, ["e2a_dimers"], **kw)


def test_test_region_errors_match_hand_computation():
    # test frames 12, 13, 15 A: energy errors 0.25, 0, 0.125 eV -> MAE 0.125 eV = 125 meV
    # force component errors: frame 13 pred 0.375 vs 0.25 (2 comps x 0.125), frame 15 pred 0 vs 0.125 (2 x 0.125); 18 components -> 0.5/18 eV/A
    m = _run().metrics
    assert m["n_test_region"] == 3 and m["n_structures"] == 3
    assert m["energy_mae_meV"] == pytest.approx(125.0, rel=1e-12)
    assert m["force_mae_meV_per_A"] == pytest.approx(1000 * 0.5 / 18, rel=1e-12)


def test_tail_diagnostics_match_hand_computation():
    # ref changes by -0.125 - (-0.5) = 0.375 eV from 12 to 15 A, pred by 0 - (-0.25) = 0.25 eV -> asymptote error -125 meV
    # pred max force is below 1e-3 only at 15 A (the 13 A frame is 0.375); the reference never gets below it
    t = _run().metrics["tail"]
    assert t["ref_energy_change_meV"] == pytest.approx(375.0) and t["pred_energy_change_meV"] == pytest.approx(250.0)
    assert t["asymptote_error_meV"] == pytest.approx(-125.0)
    assert t["pred_force_range_A"] == 15.0 and t["ref_force_range_A"] is None
    assert t["pred_force_exactly_zero_at_largest"] is True


def test_force_range_edge_cases():
    c = np.array([3.0, 1.0, 2.0])
    assert force_range(c, np.array([0.0, 0.0, 0.0]), 1e-3) == 1.0
    assert force_range(c, np.array([0.5, 0.5, 0.5]), 1e-3) is None
    assert force_range(c, np.array([0.0, 0.5, 0.0]), 1e-3) == 2.0  # sorted: 1:0.5 (above), 2:0, 3:0


def test_points_and_json(tmp_path):
    res = _run()
    pts = res.details["points"]
    assert [p["coordinate"] for p in pts] == [10.0, 12.0, 13.0, 15.0]
    assert [p["in_test_region"] for p in pts] == [False, True, True, True]
    (tmp_path / "metrics.json").write_text("{}")
    assert schema.read_result(schema.write_result(res, str(tmp_path), tag="CC")).protocol == "binding_curve"


def test_empty_test_region_is_an_error():
    with pytest.raises(ValueError, match="test range"):
        _run(cfg=BindingCurveConfig(test_range=(20.0, 25.0)))


def test_whole_set_when_no_test_range():
    assert _run(cfg=BindingCurveConfig(test_range=None)).metrics["n_test_region"] == 4


def test_sn2_reaction_coordinate_hand_values():
    # frame 0: C at origin, F at 1.5, I at 2.0 -> 1.5 - 2.0 = -0.5; frame 1: I (first halogen) at 3.0, F at 1.5 -> 1.5
    pos = np.zeros((2, 6, 3))
    z = np.array([[6, 1, 1, 1, 9, 53], [53, 6, 1, 1, 1, 9]])
    pos[0, 4, 0], pos[0, 5, 0] = 1.5, -2.0
    pos[1, 0, 0], pos[1, 5, 0] = 3.0, 1.5
    np.testing.assert_array_equal(sn2_reaction_coordinate(pos, z), [-0.5, 1.5])
    with pytest.raises(ValueError):
        sn2_reaction_coordinate(pos, np.array([[6, 1, 1, 1, 1, 9]] * 2))
