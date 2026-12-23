from __future__ import annotations

import json

import numpy as np
import pytest
import torch

pytest.importorskip("ase")

from ase import Atoms  # noqa: E402
from ase.calculators.lj import LennardJones  # noqa: E402

from baselines.export import export_splits as es  # noqa: E402
from baselines.export.extxyz import (  # noqa: E402
    CHARGE_KEY, ENERGY_KEY, format_frame, frame_charge, frame_is_periodic, read_extxyz, write_extxyz,
)

# multiples of 2**-10 print exactly with 10 decimals, so positions survive the writer bit for bit
Q = 2.0 ** -10
CELL = np.array([[6.0, 0.0, 0.0], [1.5, 5.5, 0.0], [0.25, 0.5, 7.0]])


def _positions():
    return np.array([[0.0, 0.0, 0.0], [1.5, 0.25, 0.0], [5.5, 5.0, 6.75]]) + 7 * Q


def _frame(**kw):
    return {"atomic_numbers": [18, 18, 18], "positions": _positions(), "energy": -1.25, **kw}


def test_cell_pbc_and_charge_round_trip_exactly(tmp_path):
    path = tmp_path / "a.xyz"
    write_extxyz(str(path), [_frame(cell=CELL, pbc=[True, True, True], charge=-1.0), _frame(cell=CELL, pbc=[True, True, False], charge=2.0)])
    a, b = read_extxyz(str(path))
    assert np.array_equal(a.cell.array, CELL) and a.pbc.tolist() == [True] * 3
    assert b.pbc.tolist() == [True, True, False]
    assert [frame_charge(a), frame_charge(b)] == [-1.0, 2.0]
    assert np.array_equal(a.get_positions(), _positions())
    assert frame_is_periodic(a) and frame_is_periodic(b)


def test_cell_with_all_pbc_off_keeps_the_lattice(tmp_path):
    path = tmp_path / "a.xyz"
    write_extxyz(str(path), [_frame(cell=CELL, pbc=[False] * 3)])
    atoms = read_extxyz(str(path))[0]
    assert np.array_equal(atoms.cell.array, CELL) and not frame_is_periodic(atoms)


def test_frame_without_cell_has_the_legacy_header_byte_for_byte():
    text = format_frame([1], np.zeros((1, 3)), 0.5)
    assert text.splitlines()[1] == 'Properties=species:S:1:pos:R:3 REF_energy=0.5 pbc="F F F"'


def test_legacy_exports_without_a_lattice_still_load(tmp_path):
    path = tmp_path / "old.xyz"
    path.write_text(
        '2\nProperties=species:S:1:pos:R:3:REF_forces:R:3 REF_energy=-3.5 pbc="F F F"\nH 0 0 0 0 0 1\nH 0 0 0.75 0 0 -1\n'
        '2\nProperties=species:S:1:pos:R:3 REF_energy=-3.0 pbc="F F F" total_charge=1.0\nH 0 0 0\nH 0 0 0.8\n')
    a, b = read_extxyz(str(path))
    assert not frame_is_periodic(a) and not np.any(a.cell.array)
    assert a.info[ENERGY_KEY] == -3.5 and frame_charge(a) == 0.0 and CHARGE_KEY not in a.info
    assert frame_charge(b) == 1.0


@pytest.mark.parametrize("kw", [{"pbc": [True, False, False]}, {"cell": np.zeros((3, 3)), "pbc": [True] * 3}, {"cell": np.eye(2)}, {"cell": CELL, "pbc": [True, True]}])
def test_inconsistent_cell_and_pbc_are_rejected(kw):
    with pytest.raises(ValueError):
        format_frame([1, 1, 1], _positions(), 0.0, **kw)


class PeriodicDataset:
    def __init__(self, n, cell_columns=CELL.T, pbc=(True, True, True)):
        self.items = [{
            "x": torch.tensor(_positions() + i * Q, dtype=torch.float64), "atomic_numbers": torch.tensor([18, 18, 18]), "energy": torch.tensor(float(i)),
            "forces": torch.zeros(3, 3), "cell": torch.tensor(cell_columns), "pbc": torch.tensor(pbc), "charge": torch.tensor(1.0),
        } for i in range(n)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def test_export_splits_writes_the_dataset_cell_as_rows_and_marks_the_record_periodic(tmp_path, monkeypatch):
    ds = [PeriodicDataset(3), PeriodicDataset(2), PeriodicDataset(2)]
    monkeypatch.setattr(es, "load_splits", lambda dataset, split, root: tuple(ds))
    rec = es.export_splits("x", "s", "root", str(tmp_path))
    atoms = read_extxyz(str(tmp_path / "train.xyz"))
    assert rec["periodic"] is True and json.load(open(tmp_path / "split.json"))["periodic"] is True
    assert all(np.array_equal(a.cell.array, CELL) and a.pbc.all() for a in atoms)


def test_molecule_datasets_stay_non_periodic(tmp_path, monkeypatch):
    from baselines.tests.test_export import FakeDataset

    ds = [FakeDataset(3), FakeDataset(2, seed=1), FakeDataset(2, seed=2)]
    monkeypatch.setattr(es, "load_splits", lambda dataset, split, root: tuple(ds))
    rec = es.export_splits("x", "s", "root", str(tmp_path))
    atoms = read_extxyz(str(tmp_path / "train.xyz"))
    assert rec["periodic"] is False and not any(frame_is_periodic(a) for a in atoms) and not any(np.any(a.cell.array) for a in atoms)


def _toy_energy(atoms):
    atoms = atoms.copy()
    atoms.calc = LennardJones(sigma=1.0, epsilon=1.0, rc=3.0, smooth=False)
    return atoms.get_potential_energy(), atoms.get_forces()


def test_periodic_energy_differs_from_the_same_atoms_as_a_molecule():
    cell = np.diag([3.0, 3.0, 3.0])
    pos = np.array([[0.0, 0.0, 0.0], [1.25, 0.0, 0.0]])
    ep, fp = _toy_energy(Atoms("Ar2", positions=pos, cell=cell, pbc=True))
    em, fm = _toy_energy(Atoms("Ar2", positions=pos))
    assert abs(ep - em) > 1e-3 and not np.allclose(fp, fm)


def test_export_read_energy_round_trip_is_exact_for_a_periodic_toy_model(tmp_path):
    atoms = Atoms("Ar3", positions=_positions(), cell=CELL, pbc=True)
    e0, f0 = _toy_energy(atoms)
    path = tmp_path / "a.xyz"
    write_extxyz(str(path), [{"atomic_numbers": [18] * 3, "positions": atoms.get_positions(), "energy": e0, "forces": f0, "cell": atoms.cell.array, "pbc": atoms.pbc}])
    back = read_extxyz(str(path))[0]
    e1, f1 = _toy_energy(back)
    assert e1 == e0 and np.array_equal(f1, f0) and back.info[ENERGY_KEY] == e0
    assert _toy_energy(Atoms("Ar3", positions=_positions()))[0] != e0  # what the old exporter produced


def test_mace_calculator_sees_the_exported_cell_and_pbc(tmp_path):
    pytest.importorskip("mace")
    from e3nn import o3
    from mace import modules, tools
    from mace.calculators import MACECalculator

    from baselines.export.extxyz import read_extxyz as read

    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(0)
        block = modules.interaction_classes["RealAgnosticResidualInteractionBlock"]
        zs = tools.AtomicNumberTable([18])
        model = modules.ScaleShiftMACE(
            r_max=4.0, num_bessel=6, num_polynomial_cutoff=5, max_ell=2, interaction_cls=block, interaction_cls_first=block, num_interactions=2,
            num_elements=1, hidden_irreps=o3.Irreps("8x0e+8x1o"), MLP_irreps=o3.Irreps("8x0e"), atomic_energies=np.zeros(1), avg_num_neighbors=4.0,
            atomic_numbers=zs.zs, correlation=2, gate=torch.nn.functional.silu, atomic_inter_scale=1.0, atomic_inter_shift=0.0)
        path = str(tmp_path / "m.model")
        torch.save(model, path)

        def energy(atoms):
            atoms = atoms.copy()
            atoms.calc = MACECalculator(model_paths=path, device="cpu", default_dtype="float64")
            return atoms.get_potential_energy()

        src = tmp_path / "a.xyz"
        write_extxyz(str(src), [_frame(cell=CELL, pbc=[True] * 3)])
        back = read(str(src))[0]
        molecule = back.copy()
        molecule.set_pbc(False)
        source = Atoms("Ar3", positions=_positions(), cell=CELL, pbc=True)
        assert abs(energy(back) - energy(molecule)) > 1e-6
        assert energy(back) == energy(source)
    finally:
        torch.set_default_dtype(old)


class _MoleculeView(LennardJones):
    # same model, but blind to cell and pbc, as a molecule-only pipeline would be
    def calculate(self, atoms=None, properties=("energy",), system_changes=()):
        atoms = atoms.copy()
        atoms.set_pbc(False)
        super().calculate(atoms, properties, system_changes)


def test_shared_evaluator_scores_a_periodic_export_with_the_cell(tmp_path):
    from baselines.evaluation import evaluate as ev

    atoms = Atoms("Ar3", positions=_positions(), cell=CELL, pbc=True)
    e0, f0 = _toy_energy(atoms)
    path = tmp_path / "test.xyz"
    write_extxyz(str(path), [{"atomic_numbers": [18] * 3, "positions": _positions(), "energy": e0, "forces": f0, "cell": CELL, "pbc": [True] * 3}])
    kw = dict(sigma=1.0, epsilon=1.0, rc=3.0, smooth=False)
    good = ev.evaluate_file(LennardJones(**kw), str(path))
    blind = ev.evaluate_file(_MoleculeView(**kw), str(path))
    # forces are written with 10 decimals (0.5e-10 eV/A per component = 5e-8 meV/A); measured 2.2e-8
    assert good["energy_mae_meV"] == 0.0 and good["force_mae_meV_per_A"] < 5e-8
    assert blind["energy_mae_meV"] > 1.0
