"""Dissimilar 90/10 split: the test set is farthest-point sampled in sorted-distance space and close train structures are removed."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_CHUNK = 512


@dataclass(frozen=True)
class DissimilarConfig:
    n_working: int = 20000
    test_frac: float = 0.1
    removal_quantile: float = 0.1
    min_group_size: int = 20
    seed: int = 0


@dataclass
class GroupReport:
    composition: tuple[int, ...]
    n_group: int
    n_test: int
    n_train: int
    n_removed: int
    tau_quantile: float
    tau_final: float
    median_train_nn: float
    min_train_to_test: float


@dataclass
class SplitResult:
    train: np.ndarray
    test: np.ndarray
    removed: np.ndarray
    unused: np.ndarray
    groups: list[GroupReport] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        return {k: int(len(getattr(self, k))) for k in ("train", "test", "removed", "unused")}


def sorted_distance_descriptor(positions: np.ndarray) -> np.ndarray:
    diff = positions[:, :, None, :] - positions[:, None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    iu = np.triu_indices(positions.shape[1], k=1)
    return np.sort(dist[:, iu[0], iu[1]], axis=1)


def _min_dist_to(x: np.ndarray, y: np.ndarray, exclude_self: bool = False) -> np.ndarray:
    """Euclidean nearest distance from every row of x to the rows of y, chunked over x."""
    y_sq = np.einsum("ij,ij->i", y, y)
    out = np.empty(len(x))
    for s in range(0, len(x), _CHUNK):
        xb = x[s : s + _CHUNK]
        d2 = np.einsum("ij,ij->i", xb, xb)[:, None] + y_sq[None, :] - 2.0 * xb @ y.T
        if exclude_self:
            d2[np.arange(len(xb)), np.arange(s, s + len(xb))] = np.inf
        out[s : s + _CHUNK] = np.sqrt(np.maximum(d2.min(axis=1), 0.0))
    return out


def farthest_point_sample(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    n = len(x)
    first = int(np.random.default_rng(seed).integers(n))
    chosen = np.empty(k, dtype=np.int64)
    chosen[0] = first
    nearest = np.linalg.norm(x - x[first], axis=1)
    for i in range(1, k):
        chosen[i] = int(np.argmax(nearest))
        nearest = np.minimum(nearest, np.linalg.norm(x - x[chosen[i]], axis=1))
    return chosen


def _split_group(desc: np.ndarray, n_test: int, cfg: DissimilarConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
    test = np.sort(farthest_point_sample(desc, n_test, cfg.seed))
    train = np.setdiff1d(np.arange(len(desc)), test)
    to_test = _min_dist_to(desc[train], desc[test])
    tau_q = float(np.quantile(_min_dist_to(desc[test], desc[train]), cfg.removal_quantile))
    tau = tau_q
    while True:
        keep = to_test > tau
        median_nn = float(np.median(_min_dist_to(desc[train[keep]], desc[train[keep]], exclude_self=True)))
        if median_nn <= tau:
            break
        tau = median_nn
    return train[keep], test, train[~keep], tau_q, tau, median_nn, float(to_test[keep].min())


def dissimilar_split(positions: np.ndarray, numbers: np.ndarray, cfg: DissimilarConfig = DissimilarConfig()) -> SplitResult:
    """Indices refer to rows of the inputs; numbers is (F, A) with 0 padding at the end, one descriptor space per composition."""
    n_frames = len(positions)
    rng = np.random.default_rng(cfg.seed)
    working = np.sort(rng.permutation(n_frames)[: cfg.n_working])
    comps, inverse = np.unique(np.sort(numbers[working], axis=1), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    result = SplitResult(*(np.empty(0, dtype=np.int64) for _ in range(4)))
    parts: dict[str, list[np.ndarray]] = {"train": [], "test": [], "removed": [], "unused": [np.setdiff1d(np.arange(n_frames), working)]}
    for g, comp in enumerate(comps):
        members = working[inverse == g]
        n_atoms = int((comp > 0).sum())
        n_test = int(round(cfg.test_frac * len(members)))
        if len(members) < cfg.min_group_size or n_test < 1:
            parts["unused"].append(members)
            continue
        desc = sorted_distance_descriptor(positions[members, :n_atoms])
        train, test, removed, tau_q, tau, med, min_tt = _split_group(desc, n_test, cfg)
        for key, idx in (("train", train), ("test", test), ("removed", removed)):
            parts[key].append(members[idx])
        result.groups.append(GroupReport(tuple(int(z) for z in comp[comp > 0]), len(members), len(test), len(train), len(removed), tau_q, tau, med, min_tt))
    for key, chunks in parts.items():
        setattr(result, key, np.sort(np.concatenate(chunks)).astype(np.int64))
    return result
