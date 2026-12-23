"""FreeSolv random and scaffold 80/10/10 splits over the records of stage_1.experiments.load_freesolv."""
from __future__ import annotations

import dataclasses
import random
from collections import defaultdict
from collections.abc import Sequence

SEEDS = (0, 1, 2, 3, 4)
KINDS = ("random", "scaffold")


@dataclasses.dataclass(frozen=True)
class SplitConfig:
    val_frac: float = 0.1
    test_frac: float = 0.1


@dataclasses.dataclass(frozen=True)
class Split:
    train: tuple[int, ...]
    val: tuple[int, ...]
    test: tuple[int, ...]


def split_sizes(n: int, cfg: SplitConfig = SplitConfig()) -> tuple[int, int, int]:
    n_val, n_test = round(cfg.val_frac * n), round(cfg.test_frac * n)
    if n_val + n_test >= n:
        raise ValueError(f"val and test fractions leave no training data for n={n}")
    return n - n_val - n_test, n_val, n_test


def random_split(n: int, seed: int, cfg: SplitConfig = SplitConfig()) -> Split:
    n_train, n_val, _ = split_sizes(n, cfg)
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return Split(tuple(sorted(order[:n_train])), tuple(sorted(order[n_train:n_train + n_val])), tuple(sorted(order[n_train + n_val:])))


def murcko_scaffold(smiles: str) -> str:
    from rdkit.Chem.Scaffolds import MurckoScaffold

    return MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles, includeChirality=False)


def scaffold_split(scaffolds: Sequence[str], seed: int, cfg: SplitConfig = SplitConfig()) -> Split:
    # Whole scaffold groups move together. Groups too big to fit in val or test go to train; the rest are shuffled by seed into test, then val, then train.
    n = len(scaffolds)
    _, n_val, n_test = split_sizes(n, cfg)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(scaffolds):
        groups[s].append(i)
    big_cut = max(n_val, n_test) / 2
    train: list[int] = [i for key in sorted(groups) if len(groups[key]) > big_cut for i in groups[key]]
    small = [groups[key] for key in sorted(groups) if len(groups[key]) <= big_cut]
    random.Random(seed).shuffle(small)
    val: list[int] = []
    test: list[int] = []
    for g in small:
        if len(test) + len(g) <= n_test:
            test.extend(g)
        elif len(val) + len(g) <= n_val:
            val.extend(g)
        else:
            train.extend(g)
    return Split(tuple(sorted(train)), tuple(sorted(val)), tuple(sorted(test)))


def freesolv_split(records: Sequence, kind: str, seed: int, cfg: SplitConfig = SplitConfig()) -> Split:
    if kind == "random":
        return random_split(len(records), seed, cfg)
    if kind == "scaffold":
        return scaffold_split([murcko_scaffold(r.smiles) for r in records], seed, cfg)
    raise ValueError(f"unknown split kind {kind!r}; expected one of {KINDS}")


def load_freesolv_split(kind: str, seed: int, path: str | None = None, cfg: SplitConfig = SplitConfig()) -> tuple[list, Split]:
    from stage_1.experiments.load_freesolv import DEFAULT_DATABASE_TXT, load_freesolv_dataset

    records = load_freesolv_dataset(path or DEFAULT_DATABASE_TXT, verbose=False)
    return records, freesolv_split(records, kind, seed, cfg)
