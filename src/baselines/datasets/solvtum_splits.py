"""Solv@TUM and combined-set splits: random pairs, held-out solutes, held-out solvents by farthest-point sampling."""
from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np

from baselines.datasets.freesolv_splits import SEEDS, Split, SplitConfig, random_split, split_sizes  # noqa: F401

KINDS = ("random", "solute", "solvent")
WATER_SMILES = "O"
MORGAN_RADIUS = 2
MORGAN_NBITS = 2048


def canonical_smiles(smiles: str) -> str:
    from rdkit import Chem

    return Chem.CanonSmiles(smiles)


def _split_by_group(keys: Sequence[str], held: dict[str, str]) -> Split:
    parts: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for i, k in enumerate(keys):
        parts[held.get(k, "train")].append(i)
    return Split(tuple(parts["train"]), tuple(parts["val"]), tuple(parts["test"]))


def solute_extrapolation_split(solute_keys: Sequence[str], seed: int, cfg: SplitConfig = SplitConfig()) -> Split:
    unique = sorted(set(solute_keys))
    _, n_val, n_test = split_sizes(len(unique), cfg)
    random.Random(seed).shuffle(unique)
    held = {k: "test" for k in unique[:n_test]} | {k: "val" for k in unique[n_test:n_test + n_val]}
    return _split_by_group(solute_keys, held)


def farthest_point_sample(x: np.ndarray, k: int, start: int, allowed: Sequence[int]) -> list[int]:
    # Greedy max-min Euclidean selection among rows `allowed`, beginning at row `start`.
    allowed = list(allowed)
    if k == 0:
        return []
    if k > len(allowed):
        raise ValueError(f"cannot pick {k} points from {len(allowed)}")
    chosen = [start]
    dist = np.linalg.norm(x[allowed] - x[start], axis=1)
    dist[allowed.index(start)] = -1.0
    while len(chosen) < k:
        pos = int(np.argmax(dist))
        chosen.append(allowed[pos])
        dist = np.minimum(dist, np.linalg.norm(x[allowed] - x[allowed[pos]], axis=1))
        dist[pos] = -1.0
    return chosen


def solvent_descriptors(smiles: Sequence[str]) -> np.ndarray:
    # Morgan bits followed by the RDKit property vector (z-scored over these solvents), as in stage_1's solvent descriptor.
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from utils.calc_props import calc_rdkit_mol_props_smiles

    bits = np.array([list(AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), MORGAN_RADIUS, nBits=MORGAN_NBITS)) for s in smiles], dtype=np.float64)
    props = np.array([calc_rdkit_mol_props_smiles(s) for s in smiles], dtype=np.float64)
    std = props.std(axis=0)
    return np.concatenate([bits, (props - props.mean(axis=0)) / np.where(std > 0, std, 1.0)], axis=1)


def solvent_extrapolation_split(
    solvent_keys: Sequence[str], descriptors: dict[str, np.ndarray], seed: int, cfg: SplitConfig = SplitConfig(), always_train: Sequence[str] = (),
) -> Split:
    # Test solvents by farthest-point sampling over all eligible solvents, then val solvents the same way over what remains; the seed picks each starting solvent.
    unique = sorted(set(solvent_keys))
    _, n_val, n_test = split_sizes(len(unique), cfg)
    eligible = [k for k in unique if k not in set(always_train)]
    x = np.stack([descriptors[k] for k in eligible])
    rng = random.Random(seed)
    held: dict[str, str] = {}
    for name, count in (("test", n_test), ("val", n_val)):
        free = [i for i, k in enumerate(eligible) if k not in held]
        picked = farthest_point_sample(x, count, rng.choice(free), free)
        held.update({eligible[i]: name for i in picked})
    return _split_by_group(solvent_keys, held)


def pair_split(pairs: Sequence, kind: str, seed: int, cfg: SplitConfig = SplitConfig(), always_train_solvents: Sequence[str] = ()) -> Split:
    if kind == "random":
        return random_split(len(pairs), seed, cfg)
    if kind == "solute":
        return solute_extrapolation_split([canonical_smiles(p.solute_smiles) for p in pairs], seed, cfg)
    if kind == "solvent":
        solvents = [canonical_smiles(p.solvent_smiles) for p in pairs]
        unique = sorted(set(solvents))
        desc = dict(zip(unique, solvent_descriptors(unique)))
        return solvent_extrapolation_split(solvents, desc, seed, cfg, always_train_solvents)
    raise ValueError(f"unknown split kind {kind!r}; expected one of {KINDS}")


def load_solvtum_split(kind: str, seed: int, cfg: SplitConfig = SplitConfig()) -> tuple[list, Split]:
    from stage_1.experiments.load_solvtum import load_solvtum_dataset

    pairs = load_solvtum_dataset(verbose=False)
    return pairs, pair_split(pairs, kind, seed, cfg)


def load_combined_split(kind: str, seed: int, cfg: SplitConfig = SplitConfig()) -> tuple[list, Split]:
    from stage_1.experiments.load_combisolv import load_combined_pairs

    pairs = load_combined_pairs(verbose=False)
    return pairs, pair_split(pairs, kind, seed, cfg, always_train_solvents=(WATER_SMILES,))
