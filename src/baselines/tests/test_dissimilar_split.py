"""L8: dissimilar split counts, no overlap, dissimilarity guarantee and determinism on a synthetic fixture."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

try:
    from baselines.datasets.splits.dissimilar import DissimilarConfig, dissimilar_split, farthest_point_sample, sorted_distance_descriptor
except ImportError:  # splits.py shadows the splits/ directory until the module is converted to a package
    _p = Path(__file__).resolve().parents[1] / "datasets" / "splits" / "dissimilar.py"
    _spec = importlib.util.spec_from_file_location("dissimilar", _p)
    _m = importlib.util.module_from_spec(_spec)
    import sys
    sys.modules["dissimilar"] = _m
    _spec.loader.exec_module(_m)
    DissimilarConfig, dissimilar_split = _m.DissimilarConfig, _m.dissimilar_split
    farthest_point_sample, sorted_distance_descriptor = _m.farthest_point_sample, _m.sorted_distance_descriptor

N_PER_COMP, ATOMS = 400, 5
CFG = DissimilarConfig(n_working=700, test_frac=0.1, removal_quantile=0.2, min_group_size=20, seed=3)


def _fixture():
    rng = np.random.default_rng(11)
    comp_a = np.array([6, 1, 1, 17, 53])
    comp_b = np.array([6, 1, 1, 9, 35])
    centers = rng.normal(scale=3.0, size=(6, ATOMS, 3))
    pos = centers[rng.integers(6, size=2 * N_PER_COMP)] + rng.normal(scale=0.4, size=(2 * N_PER_COMP, ATOMS, 3))
    numbers = np.vstack([np.tile(comp_a, (N_PER_COMP, 1)), np.tile(comp_b, (N_PER_COMP, 1))])
    return pos, numbers


def _brute_min(a, b, same=False):
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    if same:
        np.fill_diagonal(d, np.inf)
    return d.min(axis=1)


def test_descriptor_is_permutation_and_rigid_motion_invariant():
    pos, _ = _fixture()
    p = pos[:4]
    perm = np.random.default_rng(0).permutation(ATOMS)
    q, _r = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))
    np.testing.assert_allclose(sorted_distance_descriptor(p), sorted_distance_descriptor(p[:, perm] @ q.T + 5.0), atol=1e-12)
    assert sorted_distance_descriptor(p).shape == (4, ATOMS * (ATOMS - 1) // 2)


def test_fps_picks_distinct_points_and_spreads():
    x = np.random.default_rng(0).normal(size=(200, 4))
    idx = farthest_point_sample(x, 20, seed=0)
    assert len(set(idx.tolist())) == 20
    rand = np.random.default_rng(1).choice(200, 20, replace=False)
    assert _brute_min(x[idx], x[idx], same=True).min() > _brute_min(x[rand], x[rand], same=True).min()


def test_counts_no_overlap_and_partition():
    pos, numbers = _fixture()
    res = dissimilar_split(pos, numbers, CFG)
    sets = [set(a.tolist()) for a in (res.train, res.test, res.removed, res.unused)]
    assert sum(len(s) for s in sets) == len(pos)
    assert set().union(*sets) == set(range(len(pos)))
    for i in range(4):
        for j in range(i + 1, 4):
            assert not sets[i] & sets[j]
    working = len(pos) - len(res.unused)
    assert working == CFG.n_working
    assert abs(len(res.test) - CFG.test_frac * working) <= len(res.groups)
    assert res.counts() == {"train": len(res.train), "test": len(res.test), "removed": len(res.removed), "unused": len(res.unused)}
    assert [g.n_group for g in res.groups] and sum(g.n_removed for g in res.groups) == len(res.removed)


def test_dissimilarity_guarantee_checked_by_brute_force():
    pos, numbers = _fixture()
    res = dissimilar_split(pos, numbers, CFG)
    for g in res.groups:
        z = np.array(g.composition)
        rows = np.where((np.sort(numbers, axis=1) == np.sort(z)).all(axis=1))[0]
        desc = {i: d for i, d in zip(rows, sorted_distance_descriptor(pos[rows]))}
        tr = np.array([desc[i] for i in res.train if i in desc])
        te = np.array([desc[i] for i in res.test if i in desc])
        min_train_to_test = _brute_min(tr, te).min()
        median_nn_train = np.median(_brute_min(tr, tr, same=True))
        assert min_train_to_test > median_nn_train
        assert min_train_to_test == pytest.approx(g.min_train_to_test)
        assert g.tau_final >= g.tau_quantile


def test_deterministic_and_seed_sensitive():
    pos, numbers = _fixture()
    a, b = dissimilar_split(pos, numbers, CFG), dissimilar_split(pos, numbers, CFG)
    for k in ("train", "test", "removed", "unused"):
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
    c = dissimilar_split(pos, numbers, DissimilarConfig(**{**CFG.__dict__, "seed": 4}))
    assert not np.array_equal(a.test, c.test)


def test_small_groups_are_left_unused():
    pos, numbers = _fixture()
    numbers = numbers.copy()
    numbers[:5, 4] = 99
    res = dissimilar_split(pos, numbers, DissimilarConfig(n_working=800, min_group_size=20, seed=0))
    assert {0, 1, 2, 3, 4} <= set(res.unused.tolist())
