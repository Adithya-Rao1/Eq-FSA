# QM9 uncharacterized exclusion: real sizes checked arithmetically, the load path on a scaled-down copy via patched module constants.
from __future__ import annotations

from pathlib import Path

import pytest

from baselines.datasets import qm9

HARTREE_EV = 27.211386245988  # only used to decode which molecule a loaded energy belongs to; the loader's own conversion is tested elsewhere


def _write_molecule(path: Path, u0_hartree: float) -> None:
    props = ["1.0"] * 10 + [f"{u0_hartree:.6f}"] + ["0.0"] * 4
    lines = ["2", "gdb\t1\t" + "\t".join(props), "H\t0.0\t0.0\t0.0\t0.0", "H\t0.0\t0.0\t0.74\t0.0", "1000\t1000\t1000", "H\tH", "InChI=1S/H2\tInChI=1S/H2"]
    path.write_text("\n".join(lines) + "\n")


def _make_directory(root: Path, indices: list[int]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for i in indices:
        _write_molecule(root / f"dsgdb9nsd_{i:06d}.xyz", -(1.0 + i))  # molecule i has U0 = -(1+i) Hartree, so i can be decoded from the energy


def _decode(item: dict) -> int:
    return int(round(-float(item["energy"]) / 27.211386245988)) - 1


def _loaded_indices(dataset) -> list[int]:
    return [_decode(dataset[k]) for k in range(len(dataset))]


def _write_uncharacterized(path: Path, indices: list[int], preamble: bool = True) -> None:
    lines = ["Uncharacterized molecules: failed the geometry consistency check", "index  reason"] if preamble else []
    lines += [f"{i:6d}  consistency" for i in indices]
    path.write_text("\n".join(lines) + "\n")


def test_the_real_dataset_sizes_are_consistent():
    assert qm9.QM9_FULL_SIZE - qm9.QM9_N_UNCHARACTERIZED == qm9.QM9_FULL_SIZE_AFTER_EXCLUSION == 130_831
    assert qm9.QM9_TRAIN_SIZE + qm9.QM9_VAL_SIZE + qm9.QM9_TEST_SIZE == qm9.QM9_FULL_SIZE_AFTER_EXCLUSION


def test_parse_uncharacterized_indices_skips_the_preamble_and_checks_the_count(tmp_path, monkeypatch):
    monkeypatch.setattr(qm9, "QM9_N_UNCHARACTERIZED", 5)
    path = tmp_path / "uncharacterized.txt"
    _write_uncharacterized(path, [3, 9, 17, 18, 40])
    assert qm9.parse_uncharacterized_indices(str(path)) == {3, 9, 17, 18, 40}


def test_parse_uncharacterized_indices_rejects_a_wrong_count(tmp_path, monkeypatch):
    monkeypatch.setattr(qm9, "QM9_N_UNCHARACTERIZED", 5)
    path = tmp_path / "uncharacterized.txt"
    _write_uncharacterized(path, [3, 9, 17])
    with pytest.raises(ValueError, match="parsed 3 molecule indices"):
        qm9.parse_uncharacterized_indices(str(path))


@pytest.fixture
def scaled(monkeypatch):
    """40 molecules in the 'release', 6 uncharacterized, 34 left, split 24 / 4 / 6: the same structure as 133,885 -> 130,831."""
    monkeypatch.setattr(qm9, "QM9_FULL_SIZE", 40)
    monkeypatch.setattr(qm9, "QM9_N_UNCHARACTERIZED", 6)
    monkeypatch.setattr(qm9, "QM9_FULL_SIZE_AFTER_EXCLUSION", 34)
    monkeypatch.setattr(qm9, "QM9_TRAIN_SIZE", 24)
    monkeypatch.setattr(qm9, "QM9_VAL_SIZE", 4)
    monkeypatch.setattr(qm9, "QM9_TEST_SIZE", 6)
    return list(range(1, 41)), [2, 5, 11, 20, 33, 40]


def test_full_release_uses_the_exact_130831_branch_after_exclusion(tmp_path, scaled):
    indices, unc = scaled
    _make_directory(tmp_path, indices)
    _write_uncharacterized(tmp_path / "uncharacterized.txt", unc)
    train, val, test = qm9.load_qm9(str(tmp_path))
    assert (len(train), len(val), len(test)) == (24, 4, 6)
    seen = _loaded_indices(train) + _loaded_indices(val) + _loaded_indices(test)
    assert len(seen) == len(set(seen)) == 34
    assert set(seen) == set(indices) - set(unc)
    assert not set(seen) & set(unc)


def test_exclusion_does_not_change_which_molecules_each_split_gets_for_a_given_seed(tmp_path, scaled):
    indices, unc = scaled
    _make_directory(tmp_path, indices)
    _write_uncharacterized(tmp_path / "uncharacterized.txt", unc)
    a = [_loaded_indices(d) for d in qm9.load_qm9(str(tmp_path), seed=0)]
    b = [_loaded_indices(d) for d in qm9.load_qm9(str(tmp_path), seed=0)]
    c = [_loaded_indices(d) for d in qm9.load_qm9(str(tmp_path), seed=1)]
    assert a == b
    assert a != c


def test_full_release_without_the_list_raises_instead_of_using_a_nonstandard_split(tmp_path, scaled):
    indices, _ = scaled
    _make_directory(tmp_path, indices)
    with pytest.raises(FileNotFoundError, match="uncharacterized"):
        qm9.load_qm9(str(tmp_path))


def test_a_list_given_by_path_is_used(tmp_path, scaled):
    indices, unc = scaled
    _make_directory(tmp_path / "xyz", indices)
    _write_uncharacterized(tmp_path / "elsewhere.txt", unc)
    train, val, test = qm9.load_qm9(str(tmp_path / "xyz"), uncharacterized_file=str(tmp_path / "elsewhere.txt"))
    assert len(train) + len(val) + len(test) == 34


def test_other_sizes_without_a_list_keep_the_proportional_fallback(tmp_path, scaled):
    _make_directory(tmp_path, list(range(1, 18)))  # 17 files: neither the full release nor the post-exclusion size
    train, val, test = qm9.load_qm9(str(tmp_path))
    assert len(train) + len(val) + len(test) == 17
