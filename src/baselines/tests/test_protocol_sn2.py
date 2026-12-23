# SN2 generalization protocol: all, six-atom and fragment subsets against hand-computed errors on a padded fixture.
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import numpy as np
import pytest

from baselines.datasets.sn2 import SN2Data
from baselines.experiments.protocols import schema
from baselines.experiments.protocols.sn2_generalization import sn2_frames, sn2_generalization

N_ATOMS = np.array([6, 2, 6, 3])
ENERGY = np.array([0.0, 1.0, 2.0, 3.0])
PRED_ERR = np.array([0.5, -0.25, 99.0, 0.125])  # frame 2 is a training frame and is not in the test index
FORCE_ERR = {0: 0.5, 1: 0.25, 3: 0.25}  # added to the x component of every atom


def _data():
    z = np.zeros((4, 6), dtype=np.int64)
    for i, n in enumerate(N_ATOMS):
        z[i, :n] = 1
    return SN2Data(np.zeros((4, 6, 3)), z, N_ATOMS, ENERGY, np.zeros((4, 6, 3)), np.array([-1.0, 0.0, -1.0, 1.0]))


def _run():
    idx = [0, 1, 3]
    frames = sn2_frames(_data(), idx)
    pred_e = ENERGY[idx] + PRED_ERR[idx]
    pred_f = []
    for i, f in zip(idx, frames):
        p = np.zeros((len(f), 3))
        p[:, 0] = FORCE_ERR[i]
        pred_f.append(p)
    return frames, sn2_generalization(frames, pred_e, pred_f, "painn", 0, ["sn2"], {"train": 3})


def test_frames_are_trimmed_and_carry_charge():
    frames, _ = _run()
    assert [len(f) for f in frames] == [6, 2, 3]
    assert [f.info["total_charge"] for f in frames] == [-1.0, 0.0, 1.0]


def test_subset_errors_match_hand_computation():
    # energy errors 0.5 (six-atom), 0.25 and 0.125 (fragments): all 875/3 meV, six-atom 500 meV, fragments 187.5 meV
    # force errors: six-atom 6 of 18 comps at 0.5 -> 1/6 eV/A; fragments (2x0.25 + 3x0.25) over (6 + 9) comps -> 1.25/15 eV/A
    m = _run()[1].metrics
    assert m["all"]["energy_mae_meV"] == pytest.approx(875.0 / 3, rel=1e-12)
    assert m["six_atom"]["n_structures"] == 1 and m["six_atom"]["energy_mae_meV"] == pytest.approx(500.0, rel=1e-12)
    assert m["fragment"]["n_structures"] == 2 and m["fragment"]["energy_mae_meV"] == pytest.approx(187.5, rel=1e-12)
    assert m["six_atom"]["force_mae_meV_per_A"] == pytest.approx(1000 / 6, rel=1e-12)
    assert m["fragment"]["force_mae_meV_per_A"] == pytest.approx(1000 * 1.25 / 15, rel=1e-12)
    assert m["six_atom"]["energy_mae_meV_per_atom"] == pytest.approx(500.0 / 6, rel=1e-12)


def test_details_and_empty_subset(tmp_path):
    res = _run()[1]
    assert res.details["subset_sizes"] == {"all": 3, "six_atom": 1, "fragment": 2} and res.details["split_counts"] == {"train": 3}
    one = sn2_frames(_data(), [0])
    r = sn2_generalization(one, np.array([0.5]), [np.zeros((6, 3))], "m", 0, ["sn2"])
    assert r.metrics["fragment"] == {"n_structures": 0}
    (tmp_path / "metrics.json").write_text("{}")
    assert schema.read_result(schema.write_result(res, str(tmp_path))).metrics["all"]["n_structures"] == 3
