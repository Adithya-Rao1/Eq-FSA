# Tests for src/baselines/datasets/md22.py on synthetic sGDML npz files (R, z, E, F; kcal/mol), including the unit-label check.
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import numpy as np
import pytest
import torch

from baselines.datasets import md22
from baselines.tests.dataset_fixtures import expected_permutation, KCAL_PER_MOL_EV, RTOL_F32_ONE_CONVERSION, RTOL_F64_ENERGY, close, frame_of, synthetic_trajectory

MD22_N_ATOMS = 2


def _write_md22_fixture(root: Path, molecule: str, n_frames: int) -> dict[str, np.ndarray]:
    root.mkdir(parents=True, exist_ok=True)
    arrays = synthetic_trajectory(n_frames, MD22_N_ATOMS)
    arrays["E"] = arrays["E"].reshape(-1, 1)  # sGDML stores energies as (N, 1)
    np.savez(root / f"md22_{molecule}.npz", R=arrays["R"], z=arrays["z"], E=arrays["E"], F=arrays["F"])
    return arrays


def _frames(dataset) -> list[int]:
    return [frame_of(dataset[i]) for i in range(len(dataset))]


def test_load_md22_split_sizes_sum_to_n_with_paper_train_size(tmp_path):
    _write_md22_fixture(tmp_path, "buckyball-catcher", 1000)
    train, val, test = md22.load_md22(str(tmp_path), "buckyball-catcher")
    assert (len(train), len(val), len(test)) == (600, 200, 200)


def test_load_md22_odd_remainder_goes_to_test(tmp_path):
    _write_md22_fixture(tmp_path, "buckyball-catcher", 1001)
    train, val, test = md22.load_md22(str(tmp_path), "buckyball-catcher")
    assert (len(train), len(val), len(test)) == (600, 200, 201)


def test_load_md22_split_is_the_seeded_permutation_and_partitions_all_frames(tmp_path):
    _write_md22_fixture(tmp_path, "buckyball-catcher", 1000)
    train, val, test = md22.load_md22(str(tmp_path), "buckyball-catcher")
    perm = expected_permutation(1000, seed=0)
    assert _frames(train) == perm[:600]
    assert _frames(val) == perm[600:800]
    assert _frames(test) == perm[800:]
    assert sorted(_frames(train) + _frames(val) + _frames(test)) == list(range(1000))


def test_load_md22_deterministic_and_seed_sensitive(tmp_path):
    _write_md22_fixture(tmp_path, "buckyball-catcher", 1000)
    first = [_frames(d) for d in md22.load_md22(str(tmp_path), "buckyball-catcher")]
    second = [_frames(d) for d in md22.load_md22(str(tmp_path), "buckyball-catcher")]
    other = [_frames(d) for d in md22.load_md22(str(tmp_path), "buckyball-catcher", seed=1)]
    assert first == second
    assert first != other


def test_load_md22_fewer_frames_than_train_size_puts_everything_in_train(tmp_path):
    _write_md22_fixture(tmp_path, "buckyball-catcher", 500)
    train, val, test = md22.load_md22(str(tmp_path), "buckyball-catcher")
    assert (len(train), len(val), len(test)) == (500, 0, 0)


def test_load_md22_train_sizes_match_the_published_per_molecule_values(tmp_path):
    # Chmiela et al., Sci. Adv. 9, eadf0873 (2023), Table 1 training-set sizes.
    published = {
        "Ac-Ala3-NHMe": 6000, "DHA": 8000, "stachyose": 8000, "AT-AT": 3000,
        "AT-AT-CG-CG": 2000, "buckyball-catcher": 600, "double-walled_nanotube": 800,
    }
    assert set(md22.MD22_MOLECULES) == set(published)
    for molecule, expected_train in published.items():
        root = tmp_path / molecule
        n_frames = expected_train + 11
        _write_md22_fixture(root, molecule, n_frames)
        train, val, test = md22.load_md22(str(root), molecule)
        assert len(train) == expected_train
        assert len(train) + len(val) + len(test) == n_frames
        assert (len(val), len(test)) == (5, 6)


def test_load_md22_converts_units_and_flattens_energy_shape(tmp_path):
    arrays = _write_md22_fixture(tmp_path, "buckyball-catcher", 1000)
    train, _, _ = md22.load_md22(str(tmp_path), "buckyball-catcher")
    item = train[0]
    frame = frame_of(item)
    assert item["energy"].shape == ()
    close(item["energy"].item(), arrays["E"][frame, 0] * KCAL_PER_MOL_EV, RTOL_F64_ENERGY)
    close(item["forces"].numpy(), arrays["F"][frame] * KCAL_PER_MOL_EV, RTOL_F32_ONE_CONVERSION)
    assert torch.equal(item["x"], torch.from_numpy(arrays["R"][frame]).float())
    assert item["atomic_numbers"].dtype == torch.long and item["atomic_numbers"].tolist() == [8, 1]
    assert set(item) == {"x", "atomic_numbers", "energy", "forces"}


def test_load_md22_unknown_molecule_raises_value_error(tmp_path):
    with pytest.raises(ValueError, match="unknown MD22 molecule"):
        md22.load_md22(str(tmp_path), "caffeine")


def test_load_md22_missing_archive_raises_not_implemented_with_filename(tmp_path):
    with pytest.raises(NotImplementedError, match="MD22 archive not found") as excinfo:
        md22.load_md22(str(tmp_path), "DHA")
    assert "md22_DHA.npz" in str(excinfo.value)


def _md22_npz(path, **extra):
    n, atoms = 4, 3
    np.savez(path, R=np.zeros((n, atoms, 3)), z=np.array([1, 1, 8]), E=np.zeros((n, 1)), F=np.zeros((n, atoms, 3)), **extra)


@pytest.mark.parametrize("extra", [dict(r_unit=np.array("Ang"), e_unit=np.array("kcal/mol")), dict(r_unit=np.array("Angstrom")), dict(e_unit=np.array("kcal/mol"))])
def test_md22_accepts_the_assumed_unit_labels(tmp_path, extra):
    _md22_npz(tmp_path / "f.npz", **extra)
    md22.check_md22_units(np.load(tmp_path / "f.npz"), "f.npz")


@pytest.mark.parametrize("extra,match", [(dict(e_unit=np.array("eV")), "e_unit"), (dict(r_unit=np.array("Bohr")), "r_unit"), (dict(r_unit=np.array("Ang"), e_unit=np.array("kJ/mol")), "e_unit")])
def test_md22_rejects_a_different_unit_label(tmp_path, extra, match):
    _md22_npz(tmp_path / "f.npz", **extra)
    with pytest.raises(ValueError, match=match):
        md22.check_md22_units(np.load(tmp_path / "f.npz"), "f.npz")


def test_md22_warns_when_the_file_has_no_unit_labels(tmp_path):
    _md22_npz(tmp_path / "f.npz")
    with pytest.warns(UserWarning, match="no r_unit / e_unit"):
        md22.check_md22_units(np.load(tmp_path / "f.npz"), "f.npz")
