from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.slurm import estimate


def test_hours_scale_with_runs_epochs_and_minutes_and_unknowns_are_listed_not_guessed():
    r = estimate.estimate({"qm9": 10, "rmd17": 100}, seeds=2, gpus=4, timings={("mace", "qm9"): 30.0}, models=("mace", "nequip"))
    assert r["rows"] == [("mace", "qm9", 2, 10, 30.0, pytest.approx(2 * 30 * 10 / 60))]
    assert r["gpu_hours"] == pytest.approx(10.0) and r["wall_hours"] == pytest.approx(2.5)
    assert r["unknown"] == ["mace on rmd17 (20 runs)", "nequip on qm9 (2 runs)", "nequip on rmd17 (20 runs)"]


def test_cli_override_adds_a_timing_and_the_default_table_is_used(capsys):
    assert estimate.main(["--epochs", "rmd17=10", "qm9=1", "--seeds", "1", "--gpus", "2", "--models", "schnet", "nequip",
                          "--timing", "nequip:rmd17=3"]) == 0
    out = capsys.readouterr().out
    assert "schnet" in out and "10.0" in out
    assert "nequip" in out and "NOT INCLUDED" in out and "schnet on rmd17" in out and "nequip on qm9" in out
    with pytest.raises(SystemExit):
        estimate.main(["--epochs", "qm10=3"])
