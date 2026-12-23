"""Dipeptide protocol (E2g): energy MAE per frame and per atom and force MAE on the held-out glu-arg pair."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from baselines.experiments.protocols.common import score_subset
from baselines.experiments.protocols.schema import ProtocolResult, make_result

PROTOCOL = "dipeptide"
TEST_PAIR = "glu-arg"


def dipeptide_test(
    frames: Sequence, pred_energy: np.ndarray, pred_forces: Sequence[np.ndarray], pairs: Sequence[str], model: str, seed: int | None,
    dataset_ids: list[str], test_pair: str = TEST_PAIR, split: str = "test",
) -> ProtocolResult:
    idx = [i for i, p in enumerate(pairs) if p == test_pair]
    if not idx:
        raise ValueError(f"no frame belongs to the test pair {test_pair!r}; pairs present: {sorted(set(pairs))}")
    m = score_subset(frames, pred_energy, pred_forces, idx)
    metrics = {
        "n_structures": m["n_structures"],
        "energy_mae_meV_per_frame": m["energy_mae_meV"],
        "energy_mae_meV_per_atom": m["energy_mae_meV_per_atom"],
        "force_mae_meV_per_A": m["force_mae_meV_per_A"],
        "force_rmse_meV_per_A": m["force_rmse_meV_per_A"],
    }
    details = {"test_pair": test_pair, "n_other_pairs_ignored": len(pairs) - len(idx)}
    return make_result(PROTOCOL, model, seed, dataset_ids, split, metrics, details)
