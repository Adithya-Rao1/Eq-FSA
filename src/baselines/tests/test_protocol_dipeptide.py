# Dipeptide protocol: only the glu-arg frames count; errors are hand-computed on a 4-frame fixture.
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import numpy as np
import pytest

from baselines.experiments.protocols import schema
from baselines.experiments.protocols.common import frames_from_arrays
from baselines.experiments.protocols.dipeptide import dipeptide_test

PAIRS = ["glu-arg", "asp-lys", "glu-arg", "asp-lys"]
SIZES = [3, 5, 4, 2]
E_ERR = np.array([0.25, 9.0, -0.5, 9.0])  # the asp-lys frames have errors that must be ignored


def _run(pairs=PAIRS, tmp=None):
    n = len(SIZES)
    frames = frames_from_arrays([np.ones(k, dtype=int) for k in SIZES], [np.zeros((k, 3)) for k in SIZES], np.zeros(n), [np.zeros((k, 3)) for k in SIZES])
    pred_f = [np.zeros((k, 3)) for k in SIZES]
    pred_f[0][0, 0] = 0.25
    pred_f[2][0, 0] = 0.5
    pred_f[1][:] = 7.0
    return dipeptide_test(frames, E_ERR, pred_f, pairs, "mace", 2, ["spice_dipeptides"])


def test_errors_match_hand_computation():
    # energy: |0.25|, |-0.5| -> 375 meV per frame; per atom (250/3 + 500/4)/2 meV
    # forces: one component each off by 0.25 and 0.5 over 9 + 12 = 21 components -> 0.75/21 eV/A
    m = _run().metrics
    assert m["n_structures"] == 2
    assert m["energy_mae_meV_per_frame"] == pytest.approx(375.0, rel=1e-12)
    assert m["energy_mae_meV_per_atom"] == pytest.approx((250 / 3 + 125) / 2, rel=1e-12)
    assert m["force_mae_meV_per_A"] == pytest.approx(1000 * 0.75 / 21, rel=1e-12)


def test_ignored_frames_reported_and_json(tmp_path):
    res = _run()
    assert res.details == {"test_pair": "glu-arg", "n_other_pairs_ignored": 2}
    (tmp_path / "metrics.json").write_text("{}")
    assert schema.read_result(schema.write_result(res, str(tmp_path))).split == "test"


def test_no_test_pair_is_an_error():
    with pytest.raises(ValueError, match="glu-arg"):
        _run(pairs=["asp-lys"] * 4)
