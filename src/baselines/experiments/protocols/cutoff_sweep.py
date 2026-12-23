"""Cutoff-sweep protocol (E2k): per-model error against cutoff, and whether error improves with cutoff for short-range versus long-range models."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from baselines.experiments.protocols.schema import ProtocolResult, make_result

PROTOCOL = "cutoff_sweep"
DEFAULT_METRIC = "force_mae_meV_per_A"


@dataclass(frozen=True)
class CutoffSweepConfig:
    cutoffs_A: tuple[float, ...] = (3.0, 4.5, 6.0, 8.0)
    metric: str = DEFAULT_METRIC


def _per_model(entries: Sequence[dict], cfg: CutoffSweepConfig) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for e in entries:
        m = out.setdefault(e["model"], {"long_range": bool(e["long_range"]), "values": {}})
        if m["long_range"] != bool(e["long_range"]):
            raise ValueError(f"model {e['model']!r} is marked both long-range and short-range")
        m["values"].setdefault(float(e["cutoff_A"]), []).append(float(e["metrics"][cfg.metric]))
    for m in out.values():
        have = sorted(m["values"])
        m["missing_cutoffs_A"] = [c for c in cfg.cutoffs_A if c not in m["values"]]
        m["unexpected_cutoffs_A"] = [c for c in have if c not in cfg.cutoffs_A]
        m["mean_by_cutoff"] = {c: float(np.mean(m["values"][c])) for c in have}
    return out


def _summarize(m: dict, cfg: CutoffSweepConfig) -> dict:
    cuts = [c for c in cfg.cutoffs_A if c in m["mean_by_cutoff"]]
    if len(cuts) < 2:
        return {**m, "complete": False, "relative_change": None, "slope_per_A": None, "improves": None, "monotone_decreasing": None}
    err = np.array([m["mean_by_cutoff"][c] for c in cuts])
    slope = float(np.polyfit(np.array(cuts), err, 1)[0])
    rel = float((err[-1] - err[0]) / err[0])
    return {**m, "complete": not m["missing_cutoffs_A"], "relative_change": rel, "slope_per_A": slope, "improves": rel < 0, "monotone_decreasing": bool(np.all(np.diff(err) < 0))}


def cutoff_sweep(entries: Sequence[dict], dataset_ids: list[str], cfg: CutoffSweepConfig = CutoffSweepConfig(), split: str = "test") -> ProtocolResult:
    """entries: dicts with model, long_range, cutoff_A, seed and metrics; relative_change is (err at largest cutoff - err at smallest) / err at smallest."""
    models = {name: _summarize(m, cfg) for name, m in _per_model(entries, cfg).items()}
    for m in models.values():
        m["values"] = {str(c): v for c, v in m["values"].items()}
        m["mean_by_cutoff"] = {str(c): v for c, v in m["mean_by_cutoff"].items()}
    metrics: dict = {"metric": cfg.metric, "cutoffs_A": list(cfg.cutoffs_A), "n_models": len(models)}
    for group, flag in (("short_range", False), ("long_range", True)):
        rel = [m["relative_change"] for m in models.values() if m["long_range"] == flag and m["relative_change"] is not None]
        metrics[group] = {
            "n_models": len(rel), "mean_relative_change": float(np.mean(rel)) if rel else None,
            "all_improve": bool(all(r < 0 for r in rel)) if rel else None, "any_improve": bool(any(r < 0 for r in rel)) if rel else None,
        }
    return make_result(PROTOCOL, "all", None, dataset_ids, split, metrics, {"models": models})
