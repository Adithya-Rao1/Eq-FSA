# GAFF-column evaluator against an independent hand calculation on a four-molecule fixture.
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import math
from types import SimpleNamespace

import pytest

from baselines.evaluation.gaff_column import gaff_column_metrics

EXP = [-1.0, -2.0, -3.0, -4.0]
CALC = [0.0, -4.0, 0.0, -8.0]
RECORDS = [SimpleNamespace(exp_dG=e, gaff_calc_dG=c) for e, c in zip(EXP, CALC)]
EV_PER_KCAL_PER_MOL = 4184.0 / 96485.33212331  # Faraday constant in C/mol, so 1 kcal/mol = 4184 J/mol divided by F in V
HAND_MAE, HAND_RMSE = 2.5, math.sqrt(7.5)  # errors 1, -2, 3, -4


def test_metrics_match_hand_calculation():
    m = gaff_column_metrics(RECORDS)
    assert m["n_structures"] == 4
    assert m["gaff_mae_kcal_per_mol"] == pytest.approx(HAND_MAE, rel=1e-12)
    assert m["gaff_rmse_kcal_per_mol"] == pytest.approx(HAND_RMSE, rel=1e-12)
    assert m["gaff_mae_meV"] == pytest.approx(1000 * HAND_MAE * EV_PER_KCAL_PER_MOL, rel=1e-9)
    assert m["gaff_rmse_meV"] == pytest.approx(1000 * HAND_RMSE * EV_PER_KCAL_PER_MOL, rel=1e-9)


def test_subset_by_indices():
    m = gaff_column_metrics(RECORDS, [0, 2])
    assert m["n_structures"] == 2
    assert m["gaff_mae_kcal_per_mol"] == pytest.approx(2.0, rel=1e-12)
    assert m["gaff_rmse_kcal_per_mol"] == pytest.approx(math.sqrt(5.0), rel=1e-12)


def test_empty_set_raises():
    with pytest.raises(ValueError):
        gaff_column_metrics(RECORDS, [])
