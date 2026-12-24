# Tests for src/baselines/datasets/units_check.py: re-exports of config.units and the import-time sanity assertions.
from __future__ import annotations

import importlib
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest


def test_units_check_reexports_the_config_units_objects():
    from baselines.config import units
    from baselines.datasets import units_check

    assert units_check.to_ev_angstrom is units.to_ev_angstrom
    assert units_check.HARTREE_TO_EV == units.HARTREE_TO_EV
    assert units_check.BOHR_TO_ANGSTROM == units.BOHR_TO_ANGSTROM
    assert units_check.KCAL_PER_MOL_TO_EV == units.KCAL_PER_MOL_TO_EV
    assert set(units_check.__all__) == {"to_ev_angstrom", "Number", "HARTREE_TO_EV", "BOHR_TO_ANGSTROM", "KCAL_PER_MOL_TO_EV"}


def test_units_check_constants_pass_its_own_sanity_bounds():
    from baselines.datasets import units_check

    assert 27.0 < units_check.HARTREE_TO_EV < 27.3
    assert 0.52 < units_check.BOHR_TO_ANGSTROM < 0.53
    assert 0.04 < units_check.KCAL_PER_MOL_TO_EV < 0.05
    assert units_check.to_ev_angstrom(1.0, 1.0, "ev_angstrom") == (1.0, 1.0)


@pytest.mark.parametrize("constant, bad_value", [
    ("HARTREE_TO_EV", 28.0), ("HARTREE_TO_EV", 26.0), ("BOHR_TO_ANGSTROM", 0.6), ("BOHR_TO_ANGSTROM", 1.0),
    ("KCAL_PER_MOL_TO_EV", 0.06), ("KCAL_PER_MOL_TO_EV", 4.184),
])
def test_units_check_import_time_assertion_rejects_a_corrupted_constant(monkeypatch, constant, bad_value):
    from baselines.config import units
    from baselines.datasets import units_check

    monkeypatch.setattr(units, constant, bad_value)
    try:
        with pytest.raises(AssertionError, match=constant):
            importlib.reload(units_check)
    finally:
        monkeypatch.undo()
        importlib.reload(units_check)
    assert getattr(units_check, constant) == getattr(units, constant)
