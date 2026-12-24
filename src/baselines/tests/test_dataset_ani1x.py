# Tests for src/baselines/datasets/ani1x.py on synthetic ANI-1x HDF5 files (Hartree and Hartree/Angstrom to eV).
from __future__ import annotations

import importlib
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import numpy as np
import pytest
import torch

from baselines.tests.dataset_fixtures import HARTREE_EV, RTOL_F32_TWO_STEP, RTOL_F64_ENERGY, close

ANI_ENERGY_KEY = "wb97x_dz.energy"
ANI_FORCES_KEY = "wb97x_dz.forces"


def _energy_hartree(k: int) -> float:
    return -1.0 - 0.125 * k


def _ani_conformers(first_k: int, n_atoms: int, slots: list[str]):
    # slots: "ok" | "nan_energy" | "nan_forces" | "nan_coords"; only "ok" slots consume a sample number k.
    coords, energies, forces = [], [], []
    k = first_k
    for slot in slots:
        sample_k = k if slot == "ok" else -1
        c = sample_k + np.arange(n_atoms * 3, dtype=np.float32).reshape(n_atoms, 3) * 0.25
        e = _energy_hartree(sample_k)
        f = np.full((n_atoms, 3), 2.0 * _energy_hartree(sample_k), dtype=np.float32)
        if slot == "nan_energy":
            e = float("nan")
        elif slot == "nan_forces":
            f[0, 0] = np.nan
        elif slot == "nan_coords":
            c[0, 0] = np.nan
        coords.append(c), energies.append(e), forces.append(f)
        k += slot == "ok"
    return np.stack(coords), np.array(energies, dtype=np.float64), np.stack(forces), k


def _write_ani1x_fixture(path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as fh:
        coords, energies, forces, next_k = _ani_conformers(0, 3, ["ok", "nan_energy", "ok", "nan_forces", "ok", "nan_coords", "ok"])
        group_a = fh.create_group("A")
        group_a.create_dataset("atomic_numbers", data=np.array([8, 1, 1], dtype=np.uint8))
        group_a.create_dataset("coordinates", data=coords)
        group_a.create_dataset(ANI_ENERGY_KEY, data=energies)
        group_a.create_dataset(ANI_FORCES_KEY, data=forces)

        coords, energies, forces, next_k = _ani_conformers(next_k, 2, ["ok"] * 6)
        group_b = fh.create_group("B")
        group_b.create_dataset("atomic_numbers", data=np.array([6, 1], dtype=np.uint8))
        group_b.create_dataset("coordinates", data=coords)
        group_b.create_dataset(ANI_ENERGY_KEY, data=energies)
        group_b.create_dataset(ANI_FORCES_KEY, data=forces)

        # Group C has energies but no forces dataset; group D has no energy dataset at all.
        coords, energies, _, _ = _ani_conformers(100, 2, ["ok", "ok"])
        group_c = fh.create_group("C")
        group_c.create_dataset("atomic_numbers", data=np.array([1, 1], dtype=np.uint8))
        group_c.create_dataset("coordinates", data=coords)
        group_c.create_dataset(ANI_ENERGY_KEY, data=energies)
        group_d = fh.create_group("D")
        group_d.create_dataset("atomic_numbers", data=np.array([1, 1], dtype=np.uint8))
        group_d.create_dataset("coordinates", data=coords)
    assert next_k == 10


def _ani1x_module():
    pytest.importorskip("h5py")
    return importlib.import_module("baselines.datasets.ani1x")


def _sample_k(item: dict) -> int:
    return int(round(float(item["x"][0, 0])))


def test_load_ani1x_skips_nonfinite_and_incomplete_groups_and_sums_to_ten(tmp_path):
    ani1x = _ani1x_module()
    _write_ani1x_fixture(tmp_path / "ani.h5")
    train, val, test = ani1x.load_ani1x(str(tmp_path / "ani.h5"))
    # 4 valid in A + 6 in B = 10 conformers. The split is by formula group, and with 2 groups round(2*0.8) = 2 train groups, round(2*0.1) = 0 val, 0 test, so both groups (all 10 conformers) go to train.
    assert (len(train), len(val), len(test)) == (10, 0, 0)


ANI_GROUP_COUNT = 10
ANI_CONFORMERS_PER_GROUP = 3


def _write_ani1x_many_group_fixture(path: Path) -> None:
    # Group g holds conformers with sample numbers 3g..3g+2, so _sample_k(item) // 3 recovers the group.
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as fh:
        for g in range(ANI_GROUP_COUNT):
            coords, energies, forces, _ = _ani_conformers(g * ANI_CONFORMERS_PER_GROUP, 2, ["ok"] * ANI_CONFORMERS_PER_GROUP)
            grp = fh.create_group(f"G{g}")
            grp.create_dataset("atomic_numbers", data=np.array([1, 1], dtype=np.uint8))
            grp.create_dataset("coordinates", data=coords)
            grp.create_dataset(ANI_ENERGY_KEY, data=energies)
            grp.create_dataset(ANI_FORCES_KEY, data=forces)


def _groups_per_split(splits) -> list[list[int]]:
    return [[_sample_k(d[i]) // ANI_CONFORMERS_PER_GROUP for i in range(len(d))] for d in splits]


def test_load_ani1x_split_keeps_every_group_in_exactly_one_split(tmp_path):
    ani1x = _ani1x_module()
    _write_ani1x_many_group_fixture(tmp_path / "ani.h5")
    groups = _groups_per_split(ani1x.load_ani1x(str(tmp_path / "ani.h5")))
    sets = [set(g) for g in groups]
    # No formula group may appear in two splits (conformers of one molecule must never straddle train/test).
    assert sets[0] & sets[1] == set() and sets[0] & sets[2] == set() and sets[1] & sets[2] == set()
    assert sets[0] | sets[1] | sets[2] == set(range(ANI_GROUP_COUNT))
    # Every group is present with all of its conformers, not a subset.
    for g in range(ANI_GROUP_COUNT):
        assert sum(g_list.count(g) for g_list in groups) == ANI_CONFORMERS_PER_GROUP


def test_load_ani1x_group_split_matches_seeded_shuffle_of_sorted_group_names(tmp_path):
    ani1x = _ani1x_module()
    _write_ani1x_many_group_fixture(tmp_path / "ani.h5")
    train, val, test = ani1x.load_ani1x(str(tmp_path / "ani.h5"))
    # order = G7 G8 G1 G5 G3 G4 G2 G0 | G9 | G6 -> round(10*0.8) = 8 train, round(10*0.1) = 1 val, 1 test.
    train_groups, val_groups, test_groups = (set(g) for g in _groups_per_split((train, val, test)))
    assert train_groups == {7, 8, 1, 5, 3, 4, 2, 0}
    assert val_groups == {9}
    assert test_groups == {6}
    assert (len(train), len(val), len(test)) == (8 * ANI_CONFORMERS_PER_GROUP, ANI_CONFORMERS_PER_GROUP, ANI_CONFORMERS_PER_GROUP)


def test_load_ani1x_deterministic_and_seed_sensitive(tmp_path):
    ani1x = _ani1x_module()
    _write_ani1x_many_group_fixture(tmp_path / "ani.h5")
    path = str(tmp_path / "ani.h5")
    first = _groups_per_split(ani1x.load_ani1x(path))
    second = _groups_per_split(ani1x.load_ani1x(path))
    other = _groups_per_split(ani1x.load_ani1x(path, seed=1))
    assert first == second
    assert {g for g in other[1]} == {1} and {g for g in other[2]} == {2}  # seed 1: val group G1, test group G2 (hand-derived)
    assert first != other


def test_load_ani1x_energy_is_hartree_to_ev_and_forces_are_hartree_per_angstrom_to_ev_per_angstrom(tmp_path):
    ani1x = _ani1x_module()
    _write_ani1x_fixture(tmp_path / "ani.h5")
    datasets = ani1x.load_ani1x(str(tmp_path / "ani.h5"))
    checked = 0
    for dataset in datasets:
        for i in range(len(dataset)):
            item = dataset[i]
            k = _sample_k(item)
            # ANI forces are Hartree/Angstrom, so only the energy factor applies --> no Bohr factor can apply.
            close(item["energy"].item(), _energy_hartree(k) * HARTREE_EV, RTOL_F64_ENERGY)
            close(item["forces"].numpy(), np.full(item["forces"].shape, 2.0 * _energy_hartree(k) * HARTREE_EV), RTOL_F32_TWO_STEP)
            assert item["energy"].dtype == torch.float64 and item["forces"].dtype == torch.float32
            assert item["energy"].shape == ()
            checked += 1
    assert checked == 10


def test_load_ani1x_positions_and_atomic_numbers_pass_through(tmp_path):
    ani1x = _ani1x_module()
    _write_ani1x_fixture(tmp_path / "ani.h5")
    for dataset in ani1x.load_ani1x(str(tmp_path / "ani.h5")):
        for i in range(len(dataset)):
            item = dataset[i]
            k = _sample_k(item)
            n_atoms = item["atomic_numbers"].shape[0]
            assert item["atomic_numbers"].dtype == torch.long
            assert item["atomic_numbers"].tolist() == ([8, 1, 1] if k < 4 else [6, 1])
            expected = k + np.arange(n_atoms * 3, dtype=np.float32).reshape(n_atoms, 3) * 0.25
            assert torch.equal(item["x"], torch.from_numpy(expected))
            assert item["x"].dtype == torch.float32


def test_load_ani1x_without_forces_key_yields_energy_only_samples(tmp_path):
    ani1x = _ani1x_module()
    _write_ani1x_fixture(tmp_path / "ani.h5")
    train, val, test = ani1x.load_ani1x(str(tmp_path / "ani.h5"), forces_key=None)
    # NaN forces no longer disqualify a conformer: A keeps 5 (only NaN energy / NaN coords drop), B has 6, C has 2 = 13.
    assert len(train) + len(val) + len(test) == 13
    # 3 groups (A:5, B:6, C:2 conformers): round(3*0.8) = 2 train groups, round(3*0.1) = 0 val, 1 test. Seed 0 shuffles the sorted names A,B,C to A,C,B, so train = A + C = 7 and test = B = 6.
    assert (len(train), len(val), len(test)) == (7, 0, 6)
    assert all("forces" not in d[i] for d in (train, val, test) for i in range(len(d)))


def test_load_ani1x_energy_key_absent_from_every_group_gives_empty_splits(tmp_path):
    ani1x = _ani1x_module()
    _write_ani1x_fixture(tmp_path / "ani.h5")
    splits = ani1x.load_ani1x(str(tmp_path / "ani.h5"), energy_key="ccsd(t)_cbs.energy", forces_key=None)
    assert [len(d) for d in splits] == [0, 0, 0]


def test_load_ani1x_missing_file_raises_file_not_found(tmp_path):
    ani1x = _ani1x_module()
    with pytest.raises(FileNotFoundError, match="not found"):
        ani1x.load_ani1x(str(tmp_path / "missing.h5"))


def test_ani1x_default_keys_and_fractions():
    ani1x = _ani1x_module()
    assert ani1x.ANI1X_DEFAULT_ENERGY_KEY == "wb97x_dz.energy"
    assert ani1x.ANI1X_DEFAULT_FORCES_KEY == "wb97x_dz.forces"
    assert ani1x.ANI1X_TRAIN_FRAC == 0.8 and ani1x.ANI1X_VAL_FRAC == 0.1
