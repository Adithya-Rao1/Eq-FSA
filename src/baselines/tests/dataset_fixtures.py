"""Shared constants and synthetic-trajectory helpers for the dataset loader tests."""
from __future__ import annotations

import numpy as np
import torch

HARTREE_EV = 27.211386245988
KCAL_PER_MOL_EV = 4184.0 / (6.02214076e23 * 1.602176634e-19)

RTOL_F64_ENERGY = 1e-14
RTOL_F32_ONE_CONVERSION = 2e-7
RTOL_F32_TWO_STEP = 5e-7  # ANI-1x forces conversion
RMD17_ATOMIC_NUMBERS = [8, 1, 1]


def close(actual, expected, rtol: float) -> None:
    np.testing.assert_allclose(np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64), rtol=rtol, atol=0.0)


def frame_offsets(n_atoms: int) -> np.ndarray:
    return np.arange(n_atoms * 3, dtype=np.float64).reshape(n_atoms, 3) * 0.25


def synthetic_trajectory(n_frames: int, n_atoms: int) -> dict[str, np.ndarray]:
    # Every value is a small multiple of 0.25, so float64 -> float32 is exact to isolate unit conversion errors.
    frames = np.arange(n_frames, dtype=np.float64)
    return {
        "R": frames[:, None, None] + frame_offsets(n_atoms)[None],
        "z": np.array(RMD17_ATOMIC_NUMBERS[:n_atoms] + [1] * max(0, n_atoms - len(RMD17_ATOMIC_NUMBERS)), dtype=np.uint8),
        "E": frames * 0.25,
        "F": -(frames[:, None, None] + 2.0 * frame_offsets(n_atoms)[None]),
    }


def frame_of(item: dict) -> int:
    return int(round(float(item["x"][0, 0])))


def expected_permutation(n: int, seed: int) -> list[int]:
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
