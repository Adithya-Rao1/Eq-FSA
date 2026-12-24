# L8 for Solv@TUM and the combined set: random pairs, held-out solutes and held-out solvents absent from train, farthest-point sampling.
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import numpy as np
import pytest

from baselines.datasets.freesolv_splits import SEEDS, Split, split_sizes
from baselines.datasets.solvtum_splits import (
    farthest_point_sample, pair_split, solute_extrapolation_split, solvent_distance_matrix, solvent_extrapolation_split,
)

N_SOLUTES, N_SOLVENTS = 60, 20
SOLUTES = [f"u{i}" for i in range(N_SOLUTES)]
SOLVENTS = [f"v{j}" for j in range(N_SOLVENTS)]
PAIRS = [(u, v) for u in SOLUTES for v in SOLVENTS if (int(u[1:]) + int(v[1:])) % 3 != 0]
RNG = np.random.default_rng(0)
DESC = {v: ((RNG.random(size=16) < 0.3).astype(float), RNG.normal(size=6)) for v in SOLVENTS}


def _assert_partition(split: Split, n: int):
    tr, va, te = set(split.train), set(split.val), set(split.test)
    assert tr | va | te == set(range(n)) and len(split.train) + len(split.val) + len(split.test) == n
    assert not (tr & va or tr & te or va & te)


def _keys(split: Split, keys):
    return [{keys[i] for i in part} for part in (split.train, split.val, split.test)]


@pytest.mark.parametrize("seed", SEEDS)
def test_solute_split_holds_out_solutes_and_counts_solutes(seed):
    keys = [p[0] for p in PAIRS]
    split = solute_extrapolation_split(keys, seed)
    _assert_partition(split, len(PAIRS))
    train, val, test = _keys(split, keys)
    assert not (train & val or train & test or val & test)
    assert (len(train), len(val), len(test)) == split_sizes(N_SOLUTES)
    assert solute_extrapolation_split(keys, seed) == split


@pytest.mark.parametrize("seed", SEEDS)
def test_solvent_split_holds_out_solvents_and_counts_solvents(seed):
    keys = [p[1] for p in PAIRS]
    split = solvent_extrapolation_split(keys, DESC, seed)
    _assert_partition(split, len(PAIRS))
    train, val, test = _keys(split, keys)
    assert not (train & val or train & test or val & test)
    assert (len(train), len(val), len(test)) == split_sizes(N_SOLVENTS)
    assert solvent_extrapolation_split(keys, DESC, seed) == split


def test_solvent_split_seed_changes_split_and_always_train_is_respected():
    keys = [p[1] for p in PAIRS]
    assert len({solvent_extrapolation_split(keys, DESC, s).test for s in SEEDS}) > 1
    for s in SEEDS:
        split = solvent_extrapolation_split(keys, DESC, s, always_train=("v0", "v1"))
        assert not ({"v0", "v1"} & (_keys(split, keys)[1] | _keys(split, keys)[2]))


def test_farthest_point_sample_on_a_line_matches_hand_result():
    x = np.array([[0.0], [1.0], [2.0], [5.0], [9.0], [10.0]])
    x = np.abs(x - x.T)
    assert farthest_point_sample(x, 3, 0, range(6)) == [0, 5, 3]
    assert farthest_point_sample(x, 3, 2, range(6)) == [2, 5, 3]
    assert farthest_point_sample(x, 3, 1, [1, 2, 3, 4]) == [1, 4, 3]
    assert farthest_point_sample(x, 0, 0, range(6)) == []
    with pytest.raises(ValueError):
        farthest_point_sample(x, 7, 0, range(6))


def test_farthest_point_sample_never_repeats_with_duplicate_points():
    x = np.zeros((5, 5))
    assert len(set(farthest_point_sample(x, 5, 0, range(5)))) == 5


class _Pair:
    def __init__(self, solute_smiles, solvent_smiles):
        self.solute_smiles, self.solvent_smiles = solute_smiles, solvent_smiles


def test_pair_split_on_real_smiles_with_noncanonical_duplicates():
    pytest.importorskip("rdkit")
    pytest.importorskip("torch")
    solutes = ["CCO", "OCC", "CCCO", "CCCCO", "c1ccccc1", "C1CCCCC1", "CC(=O)C", "CCN", "CCCN", "CCCCN", "CCC", "CCCC"]
    solvents = ["O", "CCO", "CCCCCC", "c1ccccc1", "CC(C)=O", "CCOCC", "ClCCl", "CC#N", "CS(C)=O", "CCCCCCCC"]
    pairs = [_Pair(u, v) for u in solutes for v in solvents]
    for kind in ("random", "solute", "solvent"):
        split = pair_split(pairs, kind, 0)
        _assert_partition(split, len(pairs))
        assert pair_split(pairs, kind, 0) == split
    split = pair_split(pairs, "solute", 1)
    from rdkit import Chem

    train, val, test = _keys(split, [Chem.CanonSmiles(p.solute_smiles) for p in pairs])
    assert not (train & val or train & test or val & test)
    split = pair_split(pairs, "solvent", 1, always_train_solvents=("O",))
    train, val, test = _keys(split, [Chem.CanonSmiles(p.solvent_smiles) for p in pairs])
    assert "O" in train and not (train & val or train & test or val & test)
    assert len(test) == split_sizes(len(solvents))[2]


def test_solvent_distance_is_the_readme_formula_scaled_to_unit_interval():
    bits = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=float)
    props = np.array([[0.0, 0.0], [3.0, 4.0], [0.0, 0.0], [6.0, 8.0]])
    d = solvent_distance_matrix(bits, props)
    # (0,1): Tanimoto 1/3; Euclid 5 of max 10 -> 0.5 * 2/3 + 0.5 * 0.5
    assert d[0, 1] == pytest.approx(0.5 * (2 / 3) + 0.25, abs=1e-15)
    # (2,3): two empty fingerprints count as identical; Euclid 10 of max 10 -> 0.5 * 0 + 0.5 * 1
    assert d[2, 3] == pytest.approx(0.5, abs=1e-15)
    assert np.allclose(d, d.T) and np.allclose(np.diag(d), 0.0) and d.min() >= 0.0 and d.max() <= 1.0
    assert solvent_distance_matrix(bits, np.zeros((4, 2)))[0, 1] == pytest.approx(0.5 * (2 / 3))


def test_stub_openbabel_lets_solvatum_style_import_work_without_the_package(monkeypatch):
    import sys

    from baselines.datasets import solvtum_splits

    monkeypatch.setitem(sys.modules, "openbabel", None)  # makes `import openbabel` raise ImportError
    monkeypatch.delitem(sys.modules, "openbabel.pybel", raising=False)
    solvtum_splits.stub_openbabel()
    from openbabel import pybel  # noqa: F401

    assert sys.modules["openbabel"].pybel is sys.modules["openbabel.pybel"]
