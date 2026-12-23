from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("ase")
torch = pytest.importorskip("torch")

from ase import Atoms  # noqa: E402

from baselines.export import longrange_export as lx  # noqa: E402
from baselines.export.extxyz import read_extxyz  # noqa: E402
from baselines.trainers import schnetpack_wrapper as sw  # noqa: E402
from baselines.trainers.spk_launch import ensure_schnetpack_importable  # noqa: E402

Q = 2.0 ** -10
CELL = np.diag([4.0, 4.5, 5.0])
CUTOFF = 5.0


def _frames(periodic, n):
    pos = np.array([[0.0, 0.0, 0.0], [2.0, 0.5, 0.0], [1.0, 3.0, 2.5]])
    return [{
        "atomic_numbers": [18, 18, 18], "positions": pos + i * Q * 7, "energy": -1.0 - i, "forces": np.zeros((3, 3)), "charge": 0.0,
        "cell": CELL if periodic else None, "pbc": np.ones(3, dtype=bool) if periodic else None,
    } for i in range(n)]


def _export(tmp_path, periodic):
    data = tmp_path / ("p" if periodic else "m")
    lx.write_splits({"train": _frames(periodic, 4), "val": _frames(periodic, 2), "test": _frames(periodic, 2)}, str(data), "toy", "toy")
    return str(data)


def _spk():
    ensure_schnetpack_importable()
    return pytest.importorskip("schnetpack")


def test_database_keeps_cell_and_pbc_and_the_neighbor_list_sees_the_images(tmp_path):
    spk = _spk()
    counts = {}
    for periodic in (True, False):
        summary = sw.build_database(_export(tmp_path, periodic), str(tmp_path / f"db{periodic}"))
        db = spk.data.ASEAtomsData(summary["db"], transforms=[spk.transform.MatScipyNeighborList(cutoff=CUTOFF)])
        item = db[0]
        counts[periodic] = int(item[spk.properties.idx_i].shape[0])
        if periodic:
            assert np.array_equal(item[spk.properties.cell].reshape(3, 3).numpy(), CELL)
            assert item[spk.properties.pbc].tolist() == [True] * 3
        else:
            assert not item[spk.properties.pbc].any()
    assert counts[True] > counts[False] == 6


def test_calculator_on_exported_periodic_frame_differs_from_molecule_and_round_trips(tmp_path):
    spk = _spk()
    torch.manual_seed(0)
    model = spk.model.NeuralNetworkPotential(
        representation=spk.representation.SchNet(
            n_atom_basis=8, n_interactions=1, radial_basis=spk.nn.GaussianRBF(n_rbf=6, cutoff=CUTOFF), cutoff_fn=spk.nn.CosineCutoff(CUTOFF)),
        input_modules=[spk.atomistic.PairwiseDistances()],
        output_modules=[spk.atomistic.Atomwise(n_in=8, output_key="energy", aggregation_mode="sum")],
    )
    path = str(tmp_path / "m.pt")
    torch.save(model, path)

    def energy(atoms):
        atoms = atoms.copy()
        atoms.calc = spk.interfaces.SpkCalculator(
            model_file=path, neighbor_list=spk.transform.MatScipyNeighborList(cutoff=CUTOFF), energy_key="energy", force_key="forces",
            energy_unit="eV", position_unit="Ang", device="cpu", dtype=torch.float32)
        return atoms.get_potential_energy()

    original = read_extxyz(f"{_export(tmp_path, True)}/test.xyz")[0]
    molecule = original.copy()
    molecule.set_pbc(False)
    assert abs(energy(original) - energy(molecule)) > 1e-6
    f = _frames(True, 1)[0]
    source = Atoms(numbers=f["atomic_numbers"], positions=f["positions"], cell=CELL, pbc=True)
    assert energy(original) == energy(source)
