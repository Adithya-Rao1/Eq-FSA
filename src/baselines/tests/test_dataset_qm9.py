# Tests for src/baselines/datasets/qm9.py on tiny synthetic QM9 extended-XYZ fixtures with hand-computed expected values (U0 in Hartree, "*^" exponents).
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import numpy as np
import pytest
import torch

from baselines.datasets import qm9
from baselines.tests.dataset_fixtures import expected_permutation, HARTREE_EV, RTOL_F64_ENERGY, close

QM9_ATOMS_METHANE_LIKE = [
    ("C", ("-0.0126981359", "1.0858041578", "0.0080009958")),
    ("H", ("0.002150416", "-0.0060313176", "1.5*^-5")),
    ("H", ("1.0117308433", "1.4637511618", "-2.0*^-6")),
    ("H", ("-0.540815069", "1.4475266138", "-0.8766437152")),
    ("H", ("-0.5238136345", "1.4379326443", "2.5*^1")),
]
QM9_ATOMS_METHANE_LIKE_PARSED = [
    [-0.0126981359, 1.0858041578, 0.0080009958],
    [0.002150416, -0.0060313176, 1.5e-5],
    [1.0117308433, 1.4637511618, -2.0e-6],
    [-0.540815069, 1.4475266138, -0.8766437152],
    [-0.5238136345, 1.4379326443, 25.0],
]
QM9_OTHER_PROPS = [
    "157.7118", "157.70997", "157.70699", "0.", "13.21", "-0.3877", "0.1171", "0.5048", "35.3641", "0.044749",
]  # A B C mu alpha homo lumo gap r2 zpve, in file order, before U0


def _write_qm9_xyz(path: Path, atoms: list[tuple[str, tuple[str, str, str]]], u0: str, extra_props: list[str] | None = None) -> None:
    props = QM9_OTHER_PROPS + [u0] + (["-40.476062", "-40.475117", "-40.498597", "6.469"] if extra_props is None else extra_props)
    lines = [str(len(atoms)), "gdb\t1\t" + "\t".join(props)]
    lines += [f"{el}\t{x}\t{y}\t{z}\t-0.535689" for el, (x, y, z) in atoms]
    lines += ["1341.307\t1341.3284\t1341.365", "C\tC", "InChI=1S/CH4/h1H4\tInChI=1S/CH4/h1H4"]
    path.write_text("\n".join(lines) + "\n")


def _write_qm9_directory(root: Path, n: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        # Molecule i has U0 = -(1 + i) Hartree so its index can be decoded back from the converted energy.
        _write_qm9_xyz(root / f"dsgdb9nsd_{i:06d}.xyz", [("H", ("0.0", "0.0", "0.0")), ("H", ("0.0", "0.0", "0.74"))], f"{-(1.0 + i):.6f}")
    (root / "README.txt").write_text("not a molecule file")


def _qm9_index(item: dict) -> int:
    return int(round(-float(item["energy"]) / HARTREE_EV)) - 1


def _indices(dataset) -> list[int]:
    return [_qm9_index(dataset[i]) for i in range(len(dataset))]


def close(actual, expected, rtol: float) -> None:
    np.testing.assert_allclose(np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64), rtol=rtol, atol=0.0)


def test_parse_qm9_molecule_file_positions_numbers_and_energy(tmp_path):
    path = tmp_path / "mol.xyz"
    _write_qm9_xyz(path, QM9_ATOMS_METHANE_LIKE, "-40.47893")
    mol = qm9.parse_qm9_molecule_file(str(path))
    assert mol.atomic_numbers.dtype == torch.long
    assert mol.atomic_numbers.tolist() == [6, 1, 1, 1, 1]
    assert mol.positions.dtype == torch.float32
    assert mol.positions.shape == (5, 3)
    assert torch.equal(mol.positions, torch.tensor(QM9_ATOMS_METHANE_LIKE_PARSED, dtype=torch.float32))
    assert mol.energy.dtype == torch.float64
    assert mol.energy.shape == ()
    close(mol.energy.item(), -40.47893 * HARTREE_EV, RTOL_F64_ENERGY)


def test_parse_qm9_molecule_file_handles_fortran_style_star_caret_exponents(tmp_path):
    path = tmp_path / "mol.xyz"
    _write_qm9_xyz(path, [("O", ("1.5*^-5", "-2.0*^-6", "3.25*^2")), ("H", ("-1.0*^-1", "0.0", "7.0*^0"))], "-76.4")
    mol = qm9.parse_qm9_molecule_file(str(path))
    assert torch.equal(mol.positions, torch.tensor([[1.5e-5, -2.0e-6, 325.0], [-0.1, 0.0, 7.0]], dtype=torch.float32))


def test_parse_qm9_molecule_file_reads_u0_not_neighbouring_columns(tmp_path):
    path = tmp_path / "mol.xyz"
    # U, H, G, Cv deliberately differ wildly from U0.
    _write_qm9_xyz(path, [("H", ("0", "0", "0"))], "-0.5", extra_props=["-111.0", "-222.0", "-333.0", "444.0"])
    mol = qm9.parse_qm9_molecule_file(str(path))
    close(mol.energy.item(), -0.5 * HARTREE_EV, RTOL_F64_ENERGY)


def test_parse_qm9_molecule_file_maps_all_five_elements(tmp_path):
    path = tmp_path / "mol.xyz"
    atoms = [(el, ("0.0", "0.0", str(float(i)))) for i, el in enumerate(["H", "C", "N", "O", "F"])]
    _write_qm9_xyz(path, atoms, "-1.0")
    assert qm9.parse_qm9_molecule_file(str(path)).atomic_numbers.tolist() == [1, 6, 7, 8, 9]


def test_parse_qm9_molecule_file_ignores_trailer_lines_after_the_atoms(tmp_path):
    path = tmp_path / "mol.xyz"
    _write_qm9_xyz(path, [("H", ("0", "0", "0")), ("H", ("0", "0", "1"))], "-1.0")
    mol = qm9.parse_qm9_molecule_file(str(path))
    assert mol.positions.shape == (2, 3)


def test_parse_qm9_molecule_file_wrong_property_count_raises_value_error(tmp_path):
    path = tmp_path / "mol.xyz"
    _write_qm9_xyz(path, [("H", ("0", "0", "0"))], "-1.0", extra_props=["-1.0", "-1.0", "-1.0"])
    with pytest.raises(ValueError, match="expected 15 scalar properties"):
        qm9.parse_qm9_molecule_file(str(path))


def test_parse_qm9_molecule_file_unsupported_element_raises_key_error(tmp_path):
    path = tmp_path / "mol.xyz"
    _write_qm9_xyz(path, [("S", ("0", "0", "0"))], "-1.0")
    with pytest.raises(KeyError):
        qm9.parse_qm9_molecule_file(str(path))


def test_qm9_property_layout_constants():
    assert len(qm9.QM9_PROPERTY_NAMES) == 15
    assert qm9.QM9_U0_INDEX == 10
    assert qm9.QM9_TRAIN_SIZE + qm9.QM9_VAL_SIZE + qm9.QM9_TEST_SIZE == qm9.QM9_FULL_SIZE_AFTER_EXCLUSION == 130_831
    assert (qm9.QM9_TRAIN_SIZE, qm9.QM9_VAL_SIZE, qm9.QM9_TEST_SIZE) == (110_000, 10_000, 10_831)


def test_qm9_dataset_item_keys_and_length(tmp_path):
    path = tmp_path / "mol.xyz"
    _write_qm9_xyz(path, QM9_ATOMS_METHANE_LIKE, "-40.47893")
    mol = qm9.parse_qm9_molecule_file(str(path))
    dataset = qm9.QM9Dataset([mol, mol, mol])
    assert len(dataset) == 3
    item = dataset[1]
    assert set(item) == {"x", "atomic_numbers", "energy"}
    assert item["x"] is mol.positions and item["energy"] is mol.energy


def test_qm9_fixed_permutation_is_a_permutation_and_deterministic():
    perm = qm9.qm9_fixed_permutation(1000)
    assert sorted(perm) == list(range(1000))
    assert perm != list(range(1000))
    assert perm == qm9.qm9_fixed_permutation(1000)
    assert all(type(i) is int for i in perm)


def test_qm9_fixed_permutation_default_seed_is_zero_and_matches_torch_randperm():
    assert qm9.qm9_fixed_permutation(200) == expected_permutation(200, seed=0)
    assert qm9.qm9_fixed_permutation(200, seed=5) == expected_permutation(200, seed=5)


def test_qm9_fixed_permutation_different_seeds_differ_and_do_not_touch_global_rng():
    torch.manual_seed(321)
    before = torch.get_rng_state()
    assert qm9.qm9_fixed_permutation(200, seed=0) != qm9.qm9_fixed_permutation(200, seed=1)
    assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.parametrize("n, expected", [(0, []), (1, [0])])
def test_qm9_fixed_permutation_degenerate_sizes(n, expected):
    assert qm9.qm9_fixed_permutation(n) == expected


def test_load_qm9_split_sizes_follow_the_110000_10000_10831_proportions(tmp_path):
    # For n=50: round(50*110000/130831 = 42.04) = 42, round(50*10000/130831 = 3.82) = 4, rest = 4.
    _write_qm9_directory(tmp_path / "qm9", 50)
    train, val, test = qm9.load_qm9(str(tmp_path / "qm9"))
    assert (len(train), len(val), len(test)) == (42, 4, 4)
    assert len(train) + len(val) + len(test) == 50


def test_load_qm9_split_follows_fixed_permutation_with_no_overlap(tmp_path):
    _write_qm9_directory(tmp_path / "qm9", 50)
    train, val, test = qm9.load_qm9(str(tmp_path / "qm9"))
    perm = expected_permutation(50, seed=0)
    assert _indices(train) == perm[:42]
    assert _indices(val) == perm[42:46]
    assert _indices(test) == perm[46:]
    assert sorted(_indices(train) + _indices(val) + _indices(test)) == list(range(50))


def test_load_qm9_is_deterministic_and_seed_sensitive(tmp_path):
    _write_qm9_directory(tmp_path / "qm9", 50)
    first = [_indices(d) for d in qm9.load_qm9(str(tmp_path / "qm9"))]
    second = [_indices(d) for d in qm9.load_qm9(str(tmp_path / "qm9"))]
    other_seed = [_indices(d) for d in qm9.load_qm9(str(tmp_path / "qm9"), seed=1)]
    assert first == second
    assert first != other_seed
    assert first == [_indices(d) for d in qm9.load_qm9(str(tmp_path / "qm9"), seed=qm9.QM9_SPLIT_SEED)]


def test_load_qm9_energy_is_converted_hartree_to_ev_and_files_sorted_by_name(tmp_path):
    root = tmp_path / "qm9"
    _write_qm9_directory(root, 5)
    train, val, test = qm9.load_qm9(str(root))
    perm = expected_permutation(5, seed=0)
    everything = [d[i] for d in (train, val, test) for i in range(len(d))]
    for item, molecule_index in zip(everything, perm):
        close(item["energy"].item(), -(1.0 + molecule_index) * HARTREE_EV, RTOL_F64_ENERGY)
        assert item["energy"].dtype == torch.float64


def test_load_qm9_ignores_non_xyz_files(tmp_path):
    _write_qm9_directory(tmp_path / "qm9", 50)
    (tmp_path / "qm9" / "notes.xyz.bak").write_text("junk")
    assert sum(len(d) for d in qm9.load_qm9(str(tmp_path / "qm9"))) == 50


def test_load_qm9_missing_files_raise_file_not_found_with_actionable_message(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match=r"No QM9 '\*\.xyz' files found"):
        qm9.load_qm9(str(tmp_path / "empty"))
    with pytest.raises(FileNotFoundError, match="No QM9"):
        qm9.load_qm9(str(tmp_path / "does_not_exist"))
