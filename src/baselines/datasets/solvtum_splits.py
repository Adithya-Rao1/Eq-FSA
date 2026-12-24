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


def farthest_point_sample(dist: np.ndarray, k: int, start: int, allowed: Sequence[int]) -> list[int]:
    # Greedy max-min selection on a square distance matrix among rows `allowed`, beginning at row `start`.
    allowed = list(allowed)
    if k == 0:
        return []
    if k > len(allowed):
        raise ValueError(f"cannot pick {k} points from {len(allowed)}")
    chosen = [start]
    nearest = dist[start, allowed].astype(np.float64)
    nearest[allowed.index(start)] = -1.0
    while len(chosen) < k:
        pos = int(np.argmax(nearest))
        chosen.append(allowed[pos])
        nearest = np.minimum(nearest, dist[allowed[pos], allowed])
        nearest[pos] = -1.0
    return chosen


def solvent_descriptors(smiles: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    # Morgan bits (n, MORGAN_NBITS) and the RDKit property vector z-scored over these solvents (n, n_props).
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from utils.calc_props import calc_rdkit_mol_props_smiles

    bits = np.array([list(AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), MORGAN_RADIUS, nBits=MORGAN_NBITS)) for s in smiles], dtype=np.float64)
    props = np.array([calc_rdkit_mol_props_smiles(s) for s in smiles], dtype=np.float64)
    std = props.std(axis=0)
    return bits, (props - props.mean(axis=0)) / np.where(std > 0, std, 1.0)


def solvent_distance_matrix(bits: np.ndarray, props: np.ndarray) -> np.ndarray:
    # D_ij = (1 - Tanimoto_ij)/2 + d_ij/2 with d the Euclidean property distance divided by its maximum, so D lies in [0, 1] (README).
    inter = bits @ bits.T
    counts = bits.sum(axis=1)
    union = counts[:, None] + counts[None, :] - inter
    tanimoto = np.where(union > 0, inter / np.where(union > 0, union, 1.0), 1.0)
    d = np.linalg.norm(props[:, None, :] - props[None, :, :], axis=-1)
    d = d / d.max() if d.max() > 0 else d
    return 0.5 * (1.0 - tanimoto) + 0.5 * d


def solvent_extrapolation_split(
    solvent_keys: Sequence[str], descriptors: dict[str, tuple[np.ndarray, np.ndarray]], seed: int, cfg: SplitConfig = SplitConfig(), always_train: Sequence[str] = (),
) -> Split:
    # Test solvents by farthest-point sampling over all eligible solvents, then val solvents the same way over what remains; the seed picks each starting solvent.
    unique = sorted(set(solvent_keys))
    _, n_val, n_test = split_sizes(len(unique), cfg)
    eligible = [k for k in unique if k not in set(always_train)]
    all_keys = sorted(descriptors)
    full = solvent_distance_matrix(np.stack([descriptors[k][0] for k in all_keys]), np.stack([descriptors[k][1] for k in all_keys]))
    pos = {k: i for i, k in enumerate(all_keys)}
    idx = [pos[k] for k in eligible]
    x = full[np.ix_(idx, idx)]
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
        bits, props = solvent_descriptors(unique)
        desc = {k: (bits[i], props[i]) for i, k in enumerate(unique)}
        return solvent_extrapolation_split(solvents, desc, seed, cfg, always_train_solvents)
    raise ValueError(f"unknown split kind {kind!r}; expected one of {KINDS}")


def stub_openbabel() -> None:
    """solvatum.ui imports openbabel at module level but the loader only calls its pure-math calculate_g_solv; no image ships openbabel."""
    import sys
    import types

    try:
        __import__("openbabel")
    except ImportError:
        stub = types.ModuleType("openbabel")
        stub.pybel = types.ModuleType("openbabel.pybel")
        sys.modules.update({"openbabel": stub, "openbabel.pybel": stub.pybel})


def load_solvtum_split(kind: str, seed: int, cfg: SplitConfig = SplitConfig()) -> tuple[list, Split]:
    stub_openbabel()
    from stage_1.experiments.load_solvtum import load_solvtum_dataset

    pairs = load_solvtum_dataset(verbose=False)
    return pairs, pair_split(pairs, kind, seed, cfg)


def load_combined_split(kind: str, seed: int, cfg: SplitConfig = SplitConfig()) -> tuple[list, Split]:
    stub_openbabel()
    from stage_1.experiments.load_combisolv import load_combined_pairs

    pairs = load_combined_pairs(verbose=False)
    return pairs, pair_split(pairs, kind, seed, cfg, always_train_solvents=(WATER_SMILES,))
