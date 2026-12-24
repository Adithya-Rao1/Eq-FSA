# Tests for src/baselines/datasets/rmd17.py on synthetic rMD17 npz and split files (kcal/mol to eV conversion, fixed index splits, validation carve-out).
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import numpy as np
import pytest
import torch

from baselines.datasets import rmd17
from baselines.tests.dataset_fixtures import KCAL_PER_MOL_EV, RMD17_ATOMIC_NUMBERS, RTOL_F32_ONE_CONVERSION, RTOL_F64_ENERGY, close, frame_of, synthetic_trajectory

RMD17_N_FRAMES = 2000
RMD17_N_ATOMS = 3


def _write_split_files(root: Path, split_index: int, train: list[int], test: list[int]) -> None:
    split_dir = root / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / f"index_train_{split_index + 1:02d}.csv").write_text("\n".join(map(str, train)) + "\n")
    (split_dir / f"index_test_{split_index + 1:02d}.csv").write_text("\n".join(map(str, test)) + "\n")


def _write_rmd17_fixture(root: Path, molecule: str = "aspirin") -> None:
    (root / "npz_data").mkdir(parents=True)
    arrays = synthetic_trajectory(RMD17_N_FRAMES, RMD17_N_ATOMS)
    np.savez(
        root / "npz_data" / f"rmd17_{molecule}.npz",
        nuclear_charges=arrays["z"], coords=arrays["R"], energies=arrays["E"], forces=arrays["F"],
    )
    even, odd = list(range(0, RMD17_N_FRAMES, 2)), list(range(1, RMD17_N_FRAMES, 2))
    _write_split_files(root, 0, train=even, test=odd)
    _write_split_files(root, 2, train=odd, test=even)


def test_load_rmd17_split_sizes_and_empty_validation(tmp_path):
    _write_rmd17_fixture(tmp_path)
    train, val, test = rmd17.load_rmd17(str(tmp_path), "aspirin")
    assert (len(train), len(val), len(test)) == (1000, 0, 1000)


def test_load_rmd17_indexes_frames_through_the_fixed_split_files(tmp_path):
    _write_rmd17_fixture(tmp_path)
    train, _, test = rmd17.load_rmd17(str(tmp_path), "aspirin", split_index=0)
    assert [frame_of(train[i]) for i in range(len(train))] == list(range(0, RMD17_N_FRAMES, 2))
    assert [frame_of(test[i]) for i in range(len(test))] == list(range(1, RMD17_N_FRAMES, 2))
    assert not {frame_of(train[i]) for i in range(len(train))} & {frame_of(test[i]) for i in range(len(test))}


def test_load_rmd17_split_index_selects_a_different_split_file_pair(tmp_path):
    _write_rmd17_fixture(tmp_path)
    train, _, test = rmd17.load_rmd17(str(tmp_path), "aspirin", split_index=2)
    assert frame_of(train[0]) == 1 and frame_of(test[0]) == 0


def test_load_rmd17_converts_kcal_per_mol_to_ev_and_kcal_per_mol_angstrom_to_ev_per_angstrom(tmp_path):
    _write_rmd17_fixture(tmp_path)
    train, _, _ = rmd17.load_rmd17(str(tmp_path), "aspirin")
    arrays = synthetic_trajectory(RMD17_N_FRAMES, RMD17_N_ATOMS)
    item = train[3]  # frame 6
    assert frame_of(item) == 6
    close(item["energy"].item(), arrays["E"][6] * KCAL_PER_MOL_EV, RTOL_F64_ENERGY)
    close(item["forces"].numpy(), arrays["F"][6] * KCAL_PER_MOL_EV, RTOL_F32_ONE_CONVERSION)
    # Hand check: E[6] = 1.5 kcal/mol -> 0.0650 eV; F[6][0, 0] = -6.0 kcal/mol/A -> -0.2602 eV/A.
    assert item["energy"].item() == pytest.approx(1.5 * 0.0433641, rel=1e-6, abs=0.0)
    assert item["forces"][0, 0].item() == pytest.approx(-6.0 * 0.0433641, rel=1e-6, abs=0.0)


def test_load_rmd17_item_dtypes_shapes_and_positions_are_not_converted(tmp_path):
    _write_rmd17_fixture(tmp_path)
    _, _, test = rmd17.load_rmd17(str(tmp_path), "aspirin")
    item = test[0]  # frame 1
    arrays = synthetic_trajectory(RMD17_N_FRAMES, RMD17_N_ATOMS)
    assert set(item) == {"x", "atomic_numbers", "energy", "forces"}
    assert item["x"].dtype == torch.float32 and item["x"].shape == (RMD17_N_ATOMS, 3)
    assert torch.equal(item["x"], torch.from_numpy(arrays["R"][1]).float())
    assert item["atomic_numbers"].dtype == torch.long and item["atomic_numbers"].tolist() == RMD17_ATOMIC_NUMBERS
    assert item["energy"].shape == () and item["energy"].dtype == torch.float64
    assert item["forces"].shape == (RMD17_N_ATOMS, 3) and item["forces"].dtype == torch.float32


def test_load_rmd17_is_deterministic(tmp_path):
    _write_rmd17_fixture(tmp_path)
    first = rmd17.load_rmd17(str(tmp_path), "aspirin")
    second = rmd17.load_rmd17(str(tmp_path), "aspirin")
    for a, b in zip(first, second):
        assert [frame_of(a[i]) for i in range(len(a))] == [frame_of(b[i]) for i in range(len(b))]


def test_load_rmd17_unknown_molecule_raises_value_error_before_touching_disk(tmp_path):
    with pytest.raises(ValueError, match="unknown rMD17 molecule"):
        rmd17.load_rmd17(str(tmp_path), "not_a_molecule")


def test_load_rmd17_missing_archive_raises_not_implemented_with_path(tmp_path):
    with pytest.raises(NotImplementedError, match="rMD17 archive not found") as excinfo:
        rmd17.load_rmd17(str(tmp_path), "aspirin")
    assert "rmd17_aspirin.npz" in str(excinfo.value)


def test_load_rmd17_missing_split_files_raise_not_implemented(tmp_path):
    (tmp_path / "npz_data").mkdir()
    arrays = synthetic_trajectory(10, RMD17_N_ATOMS)
    np.savez(
        tmp_path / "npz_data" / "rmd17_aspirin.npz",
        nuclear_charges=arrays["z"], coords=arrays["R"], energies=arrays["E"], forces=arrays["F"],
    )
    with pytest.raises(NotImplementedError, match="fixed split files not found"):
        rmd17.load_rmd17(str(tmp_path), "aspirin")


def test_load_rmd17_out_of_range_split_index_raises_value_error(tmp_path):
    _write_rmd17_fixture(tmp_path)
    with pytest.raises(ValueError, match="split_index"):
        rmd17.load_rmd17(str(tmp_path), "aspirin", split_index=5)


def test_load_rmd17_reads_the_published_rmd17_npz_key_names(tmp_path):
    (tmp_path / "npz_data").mkdir()
    arrays = synthetic_trajectory(RMD17_N_FRAMES, RMD17_N_ATOMS)
    np.savez(
        tmp_path / "npz_data" / "rmd17_aspirin.npz",
        nuclear_charges=arrays["z"], coords=arrays["R"], energies=arrays["E"], forces=arrays["F"],
    )
    even, odd = list(range(0, RMD17_N_FRAMES, 2)), list(range(1, RMD17_N_FRAMES, 2))
    _write_split_files(tmp_path, 0, train=even, test=odd)
    train, _, _ = rmd17.load_rmd17(str(tmp_path), "aspirin")
    assert len(train) == 1000


def test_rmd17_val_suffix_carves_50_validation_frames_out_of_train_and_leaves_test_alone(tmp_path):
    from baselines.datasets import loading as dataset_loading

    _write_rmd17_fixture(tmp_path)
    plain_train, _, plain_test = rmd17.load_rmd17(str(tmp_path), "aspirin")
    dataset_loading._load_all.cache_clear()
    train, val, test = dataset_loading.load_splits("rmd17:aspirin", "rmd17_split_0_val50", str(tmp_path))
    assert (len(train), len(val), len(test)) == (950, 50, 1000)
    frames = lambda ds: {frame_of(ds[i]) for i in range(len(ds))}  # noqa: E731
    assert frames(train).isdisjoint(frames(val))
    assert frames(train) | frames(val) == frames(plain_train)
    assert frames(test) == frames(plain_test)
    dataset_loading._load_all.cache_clear()
    again = dataset_loading.load_splits("rmd17:aspirin", "rmd17_split_0_val50", str(tmp_path))
    assert frames(again[1]) == frames(val)
    dataset_loading._load_all.cache_clear()


def test_carve_validation_frames_rejects_degenerate_sizes():
    from baselines.datasets.splits import carve_validation_frames

    for bad in (0, 10, 11):
        with pytest.raises(ValueError, match="n_val"):
            carve_validation_frames(list(range(10)), bad)
