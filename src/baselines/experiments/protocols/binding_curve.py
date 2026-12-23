"""Binding-curve protocol (E2a dimers, E2b SN2): test-region MAE plus tail diagnostics along a scan coordinate."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from baselines.export.extxyz import ENERGY_KEY, FORCES_KEY
from baselines.experiments.protocols.common import score_subset
from baselines.experiments.protocols.schema import ProtocolResult, make_result

PROTOCOL = "binding_curve"
EV_TO_MEV = 1000.0
HALOGENS = (9, 17, 35, 53)


@dataclass(frozen=True)
class BindingCurveConfig:
    train_range: tuple[float, float] | None = (5.0, 12.0)
    test_range: tuple[float, float] | None = (12.0, 15.0)
    force_threshold_eV_per_A: float = 1e-3
    box_A: float = 30.0


def sn2_reaction_coordinate(positions: np.ndarray, numbers: np.ndarray) -> np.ndarray:
    """d(C,X_a) - d(C,X_b) for six-atom complexes, X_a and X_b the first and second halogen by atom index; (B,6,3), (B,6) -> (B,)."""
    is_hal = np.isin(numbers, HALOGENS)
    if not np.all(is_hal.sum(axis=1) == 2) or not np.all((numbers == 6).sum(axis=1) == 1):
        raise ValueError("every frame needs exactly one carbon and two halogens")
    order = np.argsort(~is_hal, axis=1, kind="stable")[:, :2]
    carbon = np.argmax(numbers == 6, axis=1)
    rows = np.arange(len(numbers))
    dist = np.linalg.norm(positions[rows[:, None], order] - positions[rows, carbon][:, None, :], axis=-1)
    return dist[:, 0] - dist[:, 1]


def force_range(coordinate: np.ndarray, force_max: np.ndarray, threshold: float) -> float | None:
    """Smallest coordinate value beyond which every frame's max |F| is below threshold; None if the largest coordinate is still above it."""
    order = np.argsort(coordinate)
    c, f = coordinate[order], force_max[order]
    above = np.nonzero(f >= threshold)[0]
    if len(above) == 0:
        return float(c[0])
    last = above[-1]
    return None if last == len(c) - 1 else float(c[last + 1])


def _force_max(forces: Sequence[np.ndarray]) -> np.ndarray:
    return np.array([np.linalg.norm(np.asarray(f), axis=1).max() for f in forces])


def _region(coordinate: np.ndarray, rng: tuple[float, float] | None) -> np.ndarray:
    if rng is None:
        return np.arange(len(coordinate))
    return np.nonzero((coordinate >= rng[0]) & (coordinate <= rng[1]))[0]


def binding_curve(
    frames: Sequence, pred_energy: np.ndarray, pred_forces: Sequence[np.ndarray], coordinate: np.ndarray,
    model: str, seed: int | None, dataset_ids: list[str], cfg: BindingCurveConfig = BindingCurveConfig(), split: str = "test",
) -> ProtocolResult:
    coordinate = np.asarray(coordinate, dtype=np.float64)
    pred_energy = np.asarray(pred_energy, dtype=np.float64)
    test = _region(coordinate, cfg.test_range)
    if len(test) == 0:
        raise ValueError(f"no frame has a coordinate inside the test range {cfg.test_range}")
    metrics = score_subset(frames, pred_energy, pred_forces, test)
    ref_energy = np.array([a.info[ENERGY_KEY] for a in frames])
    ref_fmax = _force_max([a.arrays[FORCES_KEY] for a in frames])
    pred_fmax = _force_max(pred_forces)
    order = test[np.argsort(coordinate[test])]
    lo, hi = order[0], order[-1]
    ref_tail = ref_energy[hi] - ref_energy[lo]
    pred_tail = pred_energy[hi] - pred_energy[lo]
    tail = {
        "ref_energy_change_meV": ref_tail * EV_TO_MEV,
        "pred_energy_change_meV": pred_tail * EV_TO_MEV,
        "asymptote_error_meV": (pred_tail - ref_tail) * EV_TO_MEV,
        "ref_force_range_A": force_range(coordinate, ref_fmax, cfg.force_threshold_eV_per_A),
        "pred_force_range_A": force_range(coordinate, pred_fmax, cfg.force_threshold_eV_per_A),
        "pred_max_force_at_largest_eV_per_A": float(pred_fmax[hi]),
        "pred_force_exactly_zero_at_largest": bool(pred_fmax[hi] == 0.0),
    }
    metrics.update({"tail": tail, "force_threshold_eV_per_A": cfg.force_threshold_eV_per_A, "n_test_region": int(len(test))})
    in_test = np.zeros(len(coordinate), dtype=bool)
    in_test[test] = True
    points = [
        {"coordinate": float(coordinate[i]), "ref_energy_eV": float(ref_energy[i]), "pred_energy_eV": float(pred_energy[i]),
         "ref_force_max_eV_per_A": float(ref_fmax[i]), "pred_force_max_eV_per_A": float(pred_fmax[i]), "in_test_region": bool(in_test[i])}
        for i in np.argsort(coordinate)
    ]
    details = {"train_range": cfg.train_range, "test_range": cfg.test_range, "box_A": cfg.box_A, "points": points}
    return make_result(PROTOCOL, model, seed, dataset_ids, split, metrics, details)
