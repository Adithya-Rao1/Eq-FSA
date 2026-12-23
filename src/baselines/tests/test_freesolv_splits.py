# L8 for FreeSolv: random and scaffold split counts, disjointness, determinism, scaffold separation, database parsing.
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.datasets.freesolv_splits import SEEDS, Split, freesolv_split, load_freesolv_split, murcko_scaffold, random_split, scaffold_split, split_sizes

CORES = [
    "c1ccccc1", "c1ccncc1", "C1CCCCC1", "c1ccsc1", "c1ccoc1", "C1CCCC1", "C1CC1", "c1ccc2ccccc2c1", "c1ccc2[nH]ccc2c1", "C1CCNCC1", "C1CCOCC1",
    "c1cnccn1", "c1ccc2occc2c1", "C1CCC1", "c1cc[nH]c1", "c1ncc[nH]1", "C1CCOC1", "c1ccc2ncccc2c1", "C1CCCCCC1", "c1ccc(cc1)-c1ccccc1", "C1CCC2CCCCC2C1",
]
CHAINS = ["C", "CC", "CCC"]
ACYCLIC = ["CCO", "CCCO", "CCCCO", "CCN", "CCCN", "CCCCN", "CC(C)O", "CCCCCO", "CCCCCCO", "CC(C)(C)O"]
SMILES = [c + core for core in CORES for c in CHAINS] + ACYCLIC
FREESOLV_LINE = "{id}; {smi}; name; {exp}; 0.6; {calc}; 0.2; ref; ref; "


def _parts(split: Split):
    return set(split.train), set(split.val), set(split.test)


def _assert_partition(split: Split, n: int):
    tr, va, te = _parts(split)
    assert tr | va | te == set(range(n))
    assert len(tr) + len(va) + len(te) == n
    assert not (tr & va or tr & te or va & te)


@pytest.mark.parametrize("n,expected", [(642, (514, 64, 64)), (100, (80, 10, 10)), (10, (8, 1, 1))])
def test_split_sizes_are_80_10_10(n, expected):
    assert split_sizes(n) == expected


@pytest.mark.parametrize("seed", SEEDS)
def test_random_split_counts_and_no_overlap(seed):
    split = random_split(642, seed)
    _assert_partition(split, 642)
    assert (len(split.train), len(split.val), len(split.test)) == (514, 64, 64)


def test_random_split_is_deterministic_and_seed_dependent():
    assert random_split(642, 3) == random_split(642, 3)
    assert len({random_split(642, s).test for s in SEEDS}) == len(SEEDS)


def test_scaffold_split_groups_stay_together_and_scaffolds_are_disjoint():
    pytest.importorskip("rdkit")
    scaffolds = [murcko_scaffold(s) for s in SMILES]
    assert len(set(scaffolds)) == len(CORES) + 1
    for seed in SEEDS:
        split = scaffold_split(scaffolds, seed)
        _assert_partition(split, len(SMILES))
        by_part = [{scaffolds[i] for i in part} for part in (split.train, split.val, split.test)]
        assert not (by_part[0] & by_part[1] or by_part[0] & by_part[2] or by_part[1] & by_part[2])
        n_train, n_val, n_test = split_sizes(len(SMILES))
        max_group = len(CHAINS)
        assert abs(len(split.test) - n_test) <= max_group and abs(len(split.val) - n_val) <= max_group


def test_scaffold_split_puts_acyclic_group_in_train_and_is_deterministic():
    pytest.importorskip("rdkit")
    scaffolds = [murcko_scaffold(s) for s in SMILES]
    acyclic = {i for i, s in enumerate(scaffolds) if s == ""}
    assert acyclic and acyclic <= set(scaffold_split(scaffolds, 0).train)
    assert scaffold_split(scaffolds, 2) == scaffold_split(scaffolds, 2)
    assert len({scaffold_split(scaffolds, s).test for s in SEEDS}) > 1


def test_freesolv_split_rejects_unknown_kind():
    with pytest.raises(ValueError):
        freesolv_split([object()], "cluster", 0)


def test_load_freesolv_split_reads_file(tmp_path):
    pytest.importorskip("rdkit")
    pytest.importorskip("torch")
    lines = ["# header"] + [FREESOLV_LINE.format(id=f"m{i}", smi=s, exp=-1.0 - i, calc=-2.0 - i) for i, s in enumerate(SMILES)]
    path = tmp_path / "database.txt"
    path.write_text("\n".join(lines) + "\n")
    for kind in ("random", "scaffold"):
        records, split = load_freesolv_split(kind, 0, str(path))
        assert len(records) == len(SMILES)
        _assert_partition(split, len(records))
