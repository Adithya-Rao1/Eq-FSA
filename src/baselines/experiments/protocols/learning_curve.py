"""Learning-curve protocol (E2f water, E2c): training-set-size sweep plan and the log-log fit of error against n."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from baselines.experiments.protocols.schema import ProtocolResult, make_result

PROTOCOL = "learning_curve"
DEFAULT_METRIC = "force_mae_meV_per_A"
MIN_SIZES_FOR_FIT = 2


def sweep_plan(sizes: Sequence[int], seeds: Sequence[int], n_available: int) -> list[dict]:
    sizes = sorted(set(int(s) for s in sizes))
    if not sizes or sizes[0] < 1 or sizes[-1] > n_available:
        raise ValueError(f"sizes must lie in [1, {n_available}], got {sizes}")
    return [{"n_train": n, "seed": int(s), "fraction": n / n_available} for n in sizes for s in seeds]


def loglog_fit(n: np.ndarray, err: np.ndarray) -> dict:
    x, y = np.log(n), np.log(err)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {"slope": float(slope), "intercept": float(intercept), "r2": 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else 1.0}


def learning_curve(
    runs: Sequence[dict], model: str, dataset_ids: list[str], metric: str = DEFAULT_METRIC, split: str = "test",
) -> ProtocolResult:
    """runs: dicts with n_train, seed and metrics (the test block of a metrics.json); errors are averaged over seeds at each size."""
    by_n: dict[int, list[float]] = {}
    for r in runs:
        by_n.setdefault(int(r["n_train"]), []).append(float(r["metrics"][metric]))
    sizes = sorted(by_n)
    if len(sizes) < MIN_SIZES_FOR_FIT:
        raise ValueError(f"need at least {MIN_SIZES_FOR_FIT} distinct training sizes, got {sizes}")
    mean = np.array([np.mean(by_n[n]) for n in sizes])
    points = [
        {"n_train": n, "n_seeds": len(by_n[n]), "mean": float(np.mean(by_n[n])), "std": float(np.std(by_n[n], ddof=1)) if len(by_n[n]) > 1 else 0.0, "values": by_n[n]}
        for n in sizes
    ]
    fit = loglog_fit(np.array(sizes, dtype=np.float64), mean)
    metrics = {"metric": metric, "loglog_slope": fit["slope"], "loglog_intercept": fit["intercept"], "loglog_r2": fit["r2"], "n_sizes": len(sizes)}
    return make_result(PROTOCOL, model, None, dataset_ids, split, metrics, {"points": points})
