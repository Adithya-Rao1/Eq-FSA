# G3 retrain for the dimers: a model trained on total energies is scored on the binding-energy scale (total - energyA - energyB against inter_energy).
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("ase")

from ase import Atoms  # noqa: E402

from baselines.export.extxyz import ENERGY_KEY, FORCES_KEY  # noqa: E402
from baselines.repro import gate  # noqa: E402
from baselines.repro.checks.rules import DEVIATES, PASS, REFUSED  # noqa: E402
from baselines.repro.checks.selftest import write_run  # noqa: E402
from baselines.repro.dimer_binding import binding_frames, binding_scores  # noqa: E402

E_A, E_B = -7741.80993019298, -6221.39955938734


def _frames(inter):
    out = []
    for i, e in enumerate(inter):
        a = Atoms("C2H2", positions=np.random.default_rng(i).normal(size=(4, 3)))
        a.info.update({ENERGY_KEY: E_A + E_B + e, "energyA": E_A, "energyB": E_B, "inter_energy": e, "total_charge": 0.0})
        a.arrays[FORCES_KEY] = np.zeros((4, 3))
        out.append(a)
    return out


def test_binding_scores_resolve_microelectronvolts_on_a_1e4_eV_total():
    inter = np.array([0.0724, 0.0031, -2e-5])
    frames = _frames(inter)
    err = np.array([3e-4, -1e-4, 5e-5])  # eV, below the 1 meV float32 grid at 1.4e4 eV
    pred_total = np.array([a.info[ENERGY_KEY] for a in frames]) + err
    m = binding_scores(frames, pred_total, [np.zeros((4, 3))] * 3)
    assert m["energy_mae_meV"] == pytest.approx(1000 * np.mean(np.abs(err)), rel=1e-6)
    assert m["energy_mae_meV_per_atom"] == pytest.approx(1000 * np.mean(np.abs(err)) / 4, rel=1e-6)
    scored = np.float32(pred_total).astype(np.float64)  # what a float32 pipeline would hand over
    assert np.abs(scored - pred_total).max() > 1e-4


def test_inconsistent_monomer_energies_are_rejected():
    frames = _frames([0.1])
    frames[0].info["energyA"] += 1e-3
    with pytest.raises(ValueError, match="inter_energy"):
        binding_frames(frames)


def test_binding_frames_use_inter_energy_as_the_reference():
    assert [a.info[ENERGY_KEY] for a in binding_frames(_frames([0.5, -0.25]))] == [0.5, -0.25]


def _run(tmp_path, name, energy, **extra):
    return write_run(str(tmp_path), name, "mace_les", "e2a_dimers", "e2a_dimers", {"energy_mae_meV_per_atom": energy, "force_mae_meV_per_A": 20.0}, **extra)


def test_g3_retrain_on_dimers_needs_the_binding_scale(tmp_path):
    ref = _run(tmp_path, "ref", 1.0)
    total_scale = gate.run_gate("G3", _run(tmp_path, "total", 900.0), reference_metrics=ref, mode="retrain")
    assert total_scale["verdict"] == REFUSED and "binding scale" in total_scale["checks"][0]["reasons"][0]
    binding = gate.run_gate("G3", _run(tmp_path, "b1", 1.1, energy_scale="binding"), reference_metrics=ref, mode="retrain")
    assert binding["verdict"] == PASS
    miss = gate.run_gate("G3", _run(tmp_path, "b2", 3.0, energy_scale="binding"), reference_metrics=ref, mode="retrain")
    assert miss["verdict"] == DEVIATES
    assert any("inter_energy" in r for r in miss["checks"][0]["possible_reasons"])
