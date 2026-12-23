"""SN2 generalization protocol (E2b): scores the dissimilar test split on all frames, the six-atom complexes and the fragments separately."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from baselines.datasets.sn2 import SN2Data
from baselines.experiments.protocols.common import frames_from_arrays, score_subset
from baselines.experiments.protocols.schema import ProtocolResult, make_result

PROTOCOL = "sn2_generalization"
COMPLEX_ATOMS = 6


def sn2_frames(data: SN2Data, idx: Sequence[int]) -> list:
    idx = [int(i) for i in idx]
    n = data.n_atoms[idx]
    return frames_from_arrays(
        [data.numbers[i, :k] for i, k in zip(idx, n)], [data.positions[i, :k] for i, k in zip(idx, n)],
        data.energies[idx], [data.forces[i, :k] for i, k in zip(idx, n)], data.charges[idx],
    )


def sn2_generalization(
    test_frames: Sequence, pred_energy: np.ndarray, pred_forces: Sequence[np.ndarray], model: str, seed: int | None,
    dataset_ids: list[str], split_counts: dict[str, int] | None = None, split: str = "dissimilar_test",
) -> ProtocolResult:
    n_atoms = np.array([len(a) for a in test_frames])
    subsets = {"all": np.arange(len(test_frames)), "six_atom": np.nonzero(n_atoms == COMPLEX_ATOMS)[0], "fragment": np.nonzero(n_atoms < COMPLEX_ATOMS)[0]}
    metrics = {}
    for name, idx in subsets.items():
        metrics[name] = score_subset(test_frames, pred_energy, pred_forces, idx) if len(idx) else {"n_structures": 0}
    details = {"subset_sizes": {k: int(len(v)) for k, v in subsets.items()}, "split_counts": split_counts or {}}
    return make_result(PROTOCOL, model, seed, dataset_ids, split, metrics, details)
