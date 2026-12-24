from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("openmm")
pytest.importorskip("rdkit")
pytest.importorskip("openff.toolkit")
pytest.importorskip("openmmforcefields")
pytest.importorskip("ase")

from ase import Atoms  # noqa: E402

from baselines.classical import forcefield as ff  # noqa: E402
from baselines.config.units import EV_TO_KJ_PER_MOL  # noqa: E402
from baselines.tests.classical_fixtures import molecule, needs_ambertools, two_fragments  # noqa: E402


def test_kj_per_mol_per_ev_is_the_faraday_constant_over_1000():
    # Faraday constant F = N_A * e = 96485.33212... C/mol (CODATA 2018 value 96485.33212 is the rounded exact SI-2019 product).
    assert EV_TO_KJ_PER_MOL == pytest.approx(96.48533212, abs=5e-9)


def test_openmm_calculator_matches_a_hand_computed_harmonic_bond():
    import openmm

    k, r0 = 3000.0, 0.15  # kJ/mol/nm^2, nm
    system = openmm.System()
    for _ in range(2):
        system.addParticle(12.0)
    bond = openmm.HarmonicBondForce()
    bond.addBond(0, 1, r0, k)
    system.addForce(bond)
    calc = ff.OpenMMCalculator(system)
    atoms = Atoms("CC", positions=[[0, 0, 0], [1.7, 0, 0]], calculator=calc)  # 1.7 A = 0.17 nm: stretched by 0.02 nm
    e_kj = 0.5 * k * 0.02**2
    f_kj_nm = k * 0.02  # magnitude, pulling the atoms together
    assert atoms.get_potential_energy() == pytest.approx(e_kj / EV_TO_KJ_PER_MOL, rel=1e-12)
    f_ev_a = f_kj_nm / EV_TO_KJ_PER_MOL / 10.0
    np.testing.assert_allclose(atoms.get_forces(), [[f_ev_a, 0, 0], [-f_ev_a, 0, 0]], rtol=1e-9, atol=1e-15)


def test_mapped_smiles_reorders_atoms_to_the_dataset_order():
    # Atom maps are deliberately scrambled relative to the SMILES string order.
    mol = ff.rdmol_from_mapped_smiles("[H:3][O:1][C:2]([H:4])([H:5])[H:6]", 6)
    assert [a.GetAtomicNum() for a in mol.GetAtoms()] == [8, 6, 1, 1, 1, 1]
    assert mol.GetBondBetweenAtoms(0, 1) is not None and mol.GetBondBetweenAtoms(0, 2) is not None  # O-C and O-H
    with pytest.raises(ff.TopologyError, match="atom maps"):
        ff.rdmol_from_mapped_smiles("[H:3][O:1][C:2]([H:4])([H:5])[H:6]", 7)


def test_geometry_topology_recovers_bonds_and_orders():
    smiles, numbers, pos = molecule("CC(=O)O")  # acetic acid: has a C=O double bond
    mol = ff.rdmol_from_geometry(numbers, pos)
    ref = ff.rdmol_from_mapped_smiles(smiles, len(numbers))
    got = {(min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx())): str(b.GetBondType()) for b in mol.GetBonds()}
    want = {(min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx())): str(b.GetBondType()) for b in ref.GetBonds()}
    assert got == want
    assert ff.bonds_from_geometry(numbers, pos) == set(got)


def test_geometry_topology_refuses_oversize_molecules(monkeypatch):
    _, numbers, pos = molecule("CCO")
    monkeypatch.setattr(ff, "MAX_GEOMETRY_ATOMS", 5)
    with pytest.raises(ff.TopologyError, match="limit"):
        ff.rdmol_from_geometry(numbers, pos)


@needs_ambertools
def test_charges_are_cached_by_graph_and_reused(tmp_path):
    smiles, numbers, pos = molecule("CCO")
    a = ff.to_openff(ff.rdmol_from_mapped_smiles(smiles, len(numbers)), pos)
    assert ff.assign_charges(a, str(tmp_path)) is False
    b = ff.to_openff(ff.rdmol_from_mapped_smiles(smiles, len(numbers)), pos)
    assert ff.assign_charges(b, str(tmp_path)) is True
    np.testing.assert_array_equal(a.partial_charges.m, b.partial_charges.m)
    assert abs(float(a.partial_charges.m.sum())) < 1e-6  # neutral molecule


@needs_ambertools
@pytest.mark.parametrize("name", ["gaff2", "openff"])
def test_forces_are_the_negative_energy_gradient(tmp_path, name):
    smiles, numbers, pos = molecule("CCO")
    calc = ff.ClassicalCalculator(name, str(tmp_path))
    atoms = Atoms(numbers=numbers, positions=pos + 0.02, info={"smiles": smiles}, calculator=calc)
    analytic = atoms.get_forces()
    h = 1e-5  # Angstrom
    numeric = np.zeros_like(analytic)
    for i in range(len(atoms)):
        for d in range(3):
            e = []
            for sign in (+1, -1):
                p = atoms.get_positions().copy()
                p[i, d] += sign * h
                a2 = Atoms(numbers=numbers, positions=p, info={"smiles": smiles}, calculator=calc)
                e.append(a2.get_potential_energy())
            numeric[i, d] = -(e[0] - e[1]) / (2 * h)
    err = np.abs(analytic - numeric).max()
    print(f"{name}: max |analytic - central difference| = {err:.3e} eV/A (max |F| = {np.abs(analytic).max():.3f})")
    assert err < 1e-8


def _element_charges(off_mol, cache_dir=None):
    # Stand-in for AM1-BCC whose charge depends only on the element, so it cannot depend on atom order; neutral per molecule.
    from openff.units import unit

    q = np.array([{1: 0.1, 6: 0.0, 7: -0.4, 8: -0.5}[a.atomic_number] for a in off_mol.atoms])
    off_mol.partial_charges = (q - q.mean()) * unit.elementary_charge
    return False


@needs_ambertools
@pytest.mark.parametrize("name", ["gaff2", "openff"])
def test_multi_fragment_molecule_is_charged_per_fragment_and_independent_of_atom_order(tmp_path, name, monkeypatch):
    # Before the fix the whole 2-fragment system went to one AM1-BCC call (it failed on the base pairs and the host-guest MD22 systems).
    smiles, numbers, pos = two_fragments(8.0)
    calc = ff.ClassicalCalculator(name, str(tmp_path / "q"))
    atoms = Atoms(numbers=numbers, positions=pos, info={"smiles": smiles}, calculator=calc)
    assert np.isfinite(atoms.get_potential_energy()) and np.isfinite(atoms.get_forces()).all() and calc.failures == {}  # real AM1-BCC, per fragment
    # order mapping is checked with element-only charges. GAFF2 in OpenMM also gives amides an order-dependent energy
    # ethanol and ethylamine have no improper.
    monkeypatch.setattr(ff, "assign_charges", _element_charges)
    smiles1, numbers1, pos1 = two_fragments(8.0)
    smiles2, numbers2, pos2 = two_fragments(8.0, perm_seed=3)
    a1 = Atoms(numbers=numbers1, positions=pos1, info={"smiles": smiles1}, calculator=ff.ClassicalCalculator(name))
    a2 = Atoms(numbers=numbers2, positions=pos2, info={"smiles": smiles2}, calculator=ff.ClassicalCalculator(name))
    assert a2.calc._calcs == {}
    match = [int(np.argmin(np.linalg.norm(pos1 - p, axis=1))) for p in pos2]  # atom k of the shuffled frame is atom match[k] of the first
    assert sorted(match) == list(range(len(numbers1)))
    assert a2.get_potential_energy() == pytest.approx(a1.get_potential_energy(), abs=1e-9)
    np.testing.assert_allclose(a2.get_forces(), a1.get_forces()[match], atol=1e-9)
    assert a2.calc._calcs[a2.calc.key_for(a2)].order is not None  


@needs_ambertools
def test_multi_fragment_forces_are_the_negative_energy_gradient_and_fragments_interact(tmp_path):
    smiles, numbers, pos = two_fragments(8.0, perm_seed=5)
    calc = ff.ClassicalCalculator("gaff2", str(tmp_path / "q"))
    atoms = Atoms(numbers=numbers, positions=pos, info={"smiles": smiles}, calculator=calc)
    analytic = atoms.get_forces()
    h = 1e-5
    worst = 0.0
    for i in range(len(atoms)):
        for d in range(3):
            e = []
            for sign in (+1, -1):
                p = atoms.get_positions().copy()
                p[i, d] += sign * h
                e.append(Atoms(numbers=numbers, positions=p, info={"smiles": smiles}, calculator=calc).get_potential_energy())
            worst = max(worst, abs(analytic[i, d] + (e[0] - e[1]) / (2 * h)))
    print(f"multi-fragment: max |analytic - central difference| = {worst:.3e} eV/A")
    assert worst < 1e-8  # same central-difference argument as test_forces_are_the_negative_energy_gradient
    # The fragments see each other through the nonbonded terms: the energy changes when one is moved relative to the other.
    far_s, far_n, far_p = two_fragments(60.0)
    near_s, near_n, near_p = two_fragments(8.0)
    e_far = Atoms(numbers=far_n, positions=far_p, info={"smiles": far_s}, calculator=ff.ClassicalCalculator("gaff2", str(tmp_path / "q"))).get_potential_energy()
    e_near = Atoms(numbers=near_n, positions=near_p, info={"smiles": near_s}, calculator=ff.ClassicalCalculator("gaff2", str(tmp_path / "q"))).get_potential_energy()
    assert abs(e_near - e_far) > 1e-3
