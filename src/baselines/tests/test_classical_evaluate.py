from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("openmm")
pytest.importorskip("rdkit")
pytest.importorskip("openff.toolkit")
pytest.importorskip("openmmforcefields")
pytest.importorskip("ase")

from ase import Atoms  # noqa: E402

from baselines.classical import forcefield as ff  # noqa: E402
from baselines.classical import run as crun  # noqa: E402
from baselines.export.extxyz import read_extxyz, write_extxyz  # noqa: E402
from baselines.tests.classical_fixtures import jitter, molecule, needs_ambertools, two_fragments  # noqa: E402


def _write_frames(path, rows):
    write_extxyz(str(path), rows)


@needs_ambertools
def test_evaluate_classical_recovers_known_offsets_and_perfect_forces(tmp_path):
    smiles, numbers, pos = molecule("CCO")
    calc = ff.ClassicalCalculator("gaff2", str(tmp_path / "q"))
    rows = []
    for p in jitter(pos, 4):
        a = Atoms(numbers=numbers, positions=p, info={"smiles": smiles}, calculator=calc)
        rows.append({"atomic_numbers": numbers, "positions": p, "energy": a.get_potential_energy() + 5.0, "forces": a.get_forces(), "tags": {"smiles": smiles}})
    _write_frames(tmp_path / "test.xyz", rows)
    m = crun.evaluate_classical(str(tmp_path / "test.xyz"), "gaff2", str(tmp_path / "m.json"), str(tmp_path / "q"))
    assert m["energy_mae_meV"] == pytest.approx(5000.0, abs=1e-5)  # +5 eV on every frame, exactly (energies stored to 17 digits)
    assert m["energy_relative_mae_meV"] == pytest.approx(0.0, abs=1e-5)
    # Only the 10-decimal rounding of the stored reference forces remains: <= 5e-11 eV/A = 5e-8 meV/A per component.
    assert m["force_mae_meV_per_A"] < 5e-8
    assert m["n_molecules_parameterized"] == 1 and m["n_structures_skipped"] == 0
    assert json.load(open(tmp_path / "m.json"))["forcefield"] == "gaff-2.11"


@needs_ambertools
def test_per_molecule_offsets_need_the_group_key(tmp_path):
    calc = ff.ClassicalCalculator("openff", str(tmp_path / "q"))
    rows = []
    for smi, shift in (("CCO", 5.0), ("CO", -3.0)):
        smiles, numbers, pos = molecule(smi)
        for p in jitter(pos, 3):
            a = Atoms(numbers=numbers, positions=p, info={"smiles": smiles}, calculator=calc)
            rows.append({"atomic_numbers": numbers, "positions": p, "energy": a.get_potential_energy() + shift, "forces": a.get_forces(), "tags": {"smiles": smiles}})
    _write_frames(tmp_path / "test.xyz", rows)
    m = crun.evaluate_classical(str(tmp_path / "test.xyz"), "openff", None, str(tmp_path / "q"))
    assert m["n_relative_groups"] == 2 and m["n_relative_structures"] == 6
    assert m["energy_relative_mae_meV"] == pytest.approx(0.0, abs=1e-5)  # one offset per molecule removes the +5 / -3 eV exactly
    from baselines.evaluation.evaluate import evaluate_calculator

    pooled = evaluate_calculator(calc, read_extxyz(str(tmp_path / "test.xyz")), relative=True)
    assert pooled["energy_relative_mae_meV"] > 1000.0  # a single pooled offset cannot absorb two different shifts


@needs_ambertools
def test_unparameterizable_molecules_are_reported_not_hidden(tmp_path):
    smiles, numbers, pos = molecule("CCO")
    rows = [{"atomic_numbers": numbers, "positions": p, "energy": 0.0, "forces": np.zeros((len(numbers), 3)), "tags": {"smiles": smiles}} for p in jitter(pos, 2)]
    g = np.random.default_rng(0)
    rows.append({"atomic_numbers": [14, 1, 1, 1, 1], "positions": g.normal(size=(5, 3)), "energy": 0.0, "forces": np.zeros((5, 3)),
                 "tags": {"smiles": "[H:2][Si:1]([H:3])([H:4])[H:5]"}})  # element outside the GAFF2 organic set
    rows.append({"atomic_numbers": [6, 1], "positions": g.normal(size=(2, 3)), "energy": 0.0, "forces": np.zeros((2, 3)),
                 "tags": {"smiles": "[C:1][H:5]"}})  # atom maps are not 1..n: the graph cannot be aligned to the frame
    _write_frames(tmp_path / "test.xyz", rows)
    m = crun.evaluate_classical(str(tmp_path / "test.xyz"), "gaff2", None, str(tmp_path / "q"))
    assert m["n_structures_total"] == 4 and m["n_structures_skipped"] == 2 and m["n_molecules_skipped"] == 2
    assert m["n_molecules_parameterized"] == 1 and m["n_structures"] == 2
    reasons = " | ".join(m["skipped_reasons"].values())
    assert "organic set" in reasons and "atom maps" in reasons


@needs_ambertools
def test_charge_failure_is_reported_as_a_skip(tmp_path, monkeypatch):
    smiles, numbers, pos = molecule("CCO")

    def boom(off_mol, cache_dir=None):
        raise ff.ParameterizationError("AM1-BCC failed: SCF did not converge")

    monkeypatch.setattr(ff, "assign_charges", boom)
    rows = [{"atomic_numbers": numbers, "positions": pos, "energy": 0.0, "forces": np.zeros((len(numbers), 3)), "tags": {"smiles": smiles}}]
    _write_frames(tmp_path / "test.xyz", rows)
    m = crun.evaluate_classical(str(tmp_path / "test.xyz"), "gaff2")  # every molecule skipped: recorded, not an error
    assert m["all_skipped"] and m["n_structures"] == 0 and m["n_structures_skipped"] == 1 and m["n_molecules_parameterized"] == 0
    assert "SCF" in " ".join(m["skipped_reasons"].values()) and "energy_mae_meV" not in m


@needs_ambertools
def test_charge_failure_names_the_fragment(tmp_path, monkeypatch):
    smiles, numbers, pos = two_fragments(8.0)

    def boom(off_mol, cache_dir=None):
        raise ff.ParameterizationError("AM1-BCC failed: Unable to find sqm charges")

    monkeypatch.setattr(ff, "assign_charges", boom)
    calc = ff.ClassicalCalculator("gaff2")
    reason = calc.prepare(Atoms(numbers=numbers, positions=pos, info={"smiles": smiles}))
    assert "fragment 1 of 2" in reason and "C2H6O" in reason and "9 atoms" in reason and "net charge +0" in reason and "sqm" in reason


@needs_ambertools
def test_geometry_topology_path_for_fixed_composition_datasets(tmp_path):
    _, numbers, pos = molecule("CC(=O)O")
    calc = ff.ClassicalCalculator("gaff2", str(tmp_path / "q"))
    rows = []
    for p in jitter(pos, 5):
        a = Atoms(numbers=numbers, positions=p, calculator=calc)
        rows.append({"atomic_numbers": numbers, "positions": p, "energy": a.get_potential_energy() - 2.0, "forces": a.get_forces()})
    _write_frames(tmp_path / "test.xyz", rows)
    m = crun.evaluate_classical(str(tmp_path / "test.xyz"), "gaff2", None, str(tmp_path / "q"))
    assert m["energy_mae_meV"] == pytest.approx(2000.0, abs=1e-5) and m["energy_relative_mae_meV"] == pytest.approx(0.0, abs=1e-5)
    assert m["topology_frames_checked"] == 5 and m["topology_frames_mismatched"] == 0
    assert "n_relative_groups" not in m  # no smiles tag -> one pooled offset, as for rMD17 / MD22


@needs_ambertools
def test_topology_drift_counts_frames_whose_bonds_changed(tmp_path):
    _, numbers, pos = molecule("CCO")
    calc = ff.ClassicalCalculator("gaff2", str(tmp_path / "q"))
    good = Atoms(numbers=numbers, positions=pos)
    calc.prepare(good)
    broken_pos = pos.copy()
    broken_pos[-1] += [5.0, 0, 0]  # pull the hydroxyl hydrogen far away: that bond is gone
    d = crun.topology_drift(calc, [good, Atoms(numbers=numbers, positions=broken_pos)])
    assert d == {"topology_frames_checked": 2, "topology_frames_mismatched": 1}


def test_mixed_compositions_without_smiles_are_refused(tmp_path):
    rows = [{"atomic_numbers": z, "positions": np.random.default_rng(0).normal(size=(len(z), 3)), "energy": 0.0} for z in ([8, 1, 1], [6, 1, 1, 1, 1])]
    _write_frames(tmp_path / "test.xyz", rows)
    with pytest.raises(ValueError, match="different compositions"):
        crun.evaluate_classical(str(tmp_path / "test.xyz"), "gaff2")


@pytest.mark.parametrize("dataset", ["ani1x", "qm9"])
def test_cli_refuses_datasets_without_topology(tmp_path, dataset):
    (tmp_path / "split.json").write_text(json.dumps({"dataset": dataset, "splits": {"test": {"file": "test.xyz"}}}))
    with pytest.raises(SystemExit, match="no bond topology"):
        crun.main(["--data-dir", str(tmp_path), "--forcefield", "gaff2", "--out", str(tmp_path / "m.json")])


def test_unknown_forcefield_is_rejected():
    with pytest.raises(ValueError, match="forcefield must be"):
        ff.ClassicalCalculator("amber99")
