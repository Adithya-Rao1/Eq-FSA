"""Reader for protocol_*.json results (experiments/protocols/schema.py) and plain metrics.json files, as the Records the E2 and E4 tables are built from."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from baselines.experiments.protocols.schema import FILE_PREFIX, ProtocolResult, SchemaError, validate

RUN_DIR_SEPARATOR = "__"
CUTOFF_TABLES = (("random_charges", "E2c"), ("nacl_liquid", "E2d"), ("water", "E2f"))
SLOPE_KEY, TAIL_KEY = "learning_curve_slope", "binding_tail_mae_meV"


@dataclass(frozen=True)
class Record:
    experiment_id: str
    model: str
    seed: Optional[int]
    dataset: Optional[str] = None
    split: Optional[str] = None
    protocol: Optional[str] = None
    schema_version: Optional[int] = None
    metrics: dict = field(default_factory=dict)
    curves: dict = field(default_factory=dict)
    samples: dict = field(default_factory=dict)
    n_seeds: int = 1
    path: str = ""


def _numeric(raw: dict) -> dict:
    return {k: float(v) for k, v in raw.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)}


def flatten_metrics(metrics: dict) -> dict:
    """Numeric top-level metrics, plus those of nested blocks as <key>_<block> (block "all" keeps the bare key)."""
    flat = _numeric(metrics)
    for block, sub in metrics.items():
        if isinstance(sub, dict):
            flat.update({k if block == "all" else f"{k}_{block}": v for k, v in _numeric(sub).items()})
    return flat


def experiment_id_from_path(path: str) -> str:
    """Id before `__` in the nearest ancestor directory named like the registry's task ids (<id>__<model>_<dataset>_s<seed>)."""
    for parent in Path(path).resolve().parents:
        if RUN_DIR_SEPARATOR in parent.name:
            return parent.name.split(RUN_DIR_SEPARATOR)[0]
    raise ValueError(f"no ancestor directory of {path} has {RUN_DIR_SEPARATOR!r} in its name")


def _cutoff_table(dataset: str, default: str) -> str:
    return next((eid for prefix, eid in CUTOFF_TABLES if dataset.startswith(prefix)), default)


def _cutoff_records(res: ProtocolResult, base: dict, default_id: str) -> list:
    metric = res.metrics.get("metric", "force_mae_meV_per_A")
    out = []
    for model, m in res.details.get("models", {}).items():
        means, values = m.get("mean_by_cutoff", {}), m.get("values", {})
        cuts = sorted(means, key=float)
        metrics = {f"{metric}_cutoff_{float(c):g}": means[c] for c in cuts}
        samples = {f"{metric}_cutoff_{float(c):g}": list(values[c]) for c in cuts if c in values}
        curve = {"x": [float(c) for c in cuts], "y": [means[c] for c in cuts]}
        out.append(Record(**{**base, "experiment_id": _cutoff_table(base["dataset"], default_id)}, model=model, seed=None, metrics=_numeric(metrics),
                          curves={"cutoff_sweep": curve} if cuts else {}, samples=samples, n_seeds=min((len(v) for v in samples.values()), default=1)))
    return out


def records_from_result(res: ProtocolResult, experiment_id: str, path: str = "") -> list:
    """One Record per file; a cutoff_sweep file (model "all", seed null) becomes one seedless Record per swept model, filed under the table of its dataset."""
    base = dict(dataset=res.dataset_ids[0], split=res.split, protocol=res.protocol, schema_version=res.schema_version, path=path)
    if res.protocol == "cutoff_sweep":
        return _cutoff_records(res, base, experiment_id)
    metrics, curves, n_seeds = flatten_metrics(res.metrics), {}, 1
    points = res.details.get("points", [])
    if res.protocol == "binding_curve":
        metrics[TAIL_KEY] = metrics.get("energy_mae_meV", math.nan)
        curves = {"binding_curve": {"x": [p["coordinate"] for p in points], "y": [p["pred_energy_eV"] for p in points]},
                  "binding_curve_reference": {"x": [p["coordinate"] for p in points], "y": [p["ref_energy_eV"] for p in points]}}
    elif res.protocol == "learning_curve":
        metrics[SLOPE_KEY] = metrics.get("loglog_slope", math.nan)
        curves = {"learning_curve": {"x": [p["n_train"] for p in points], "y": [p["mean"] for p in points]}}
        n_seeds = min((p["n_seeds"] for p in points), default=1)
    return [Record(experiment_id=experiment_id, model=res.model, seed=res.seed, metrics=_numeric(metrics), curves=curves, n_seeds=n_seeds, **base)]


def read_records(root: str) -> tuple[list[Record], list[str]]:
    """Every protocol_*.json under root; other JSON files (plain metrics.json) are ignored."""
    records, problems = [], []
    for path in sorted(Path(root).rglob(f"{FILE_PREFIX}*.json")):
        try:
            res = validate(json.loads(path.read_text()))
            records += records_from_result(res, experiment_id_from_path(str(path)), str(path))
        except (OSError, json.JSONDecodeError, SchemaError, ValueError, TypeError, KeyError) as e:
            problems.append(f"{path}: {e}")
    return records, problems


def record_from_metrics_json(path: str, experiment_id: str, model: str, seed: int, dataset: Optional[str] = None, split: Optional[str] = None) -> Record:
    """ML metrics.json nest the scores under `test`; classical ones are flat."""
    data = json.loads(Path(path).read_text())
    scores = data["test"] if isinstance(data.get("test"), dict) else data
    return Record(experiment_id=experiment_id, model=model, seed=seed, dataset=dataset, split=split, metrics=_numeric(scores), path=path)
