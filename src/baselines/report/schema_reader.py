"""Minimal reader for the protocol JSON records (and ML/classical metrics.json files) that the E2 and E4 tables are built from."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

REQUIRED_KEYS = ("experiment_id", "model", "seed", "metrics")


@dataclass(frozen=True)
class Record:
    experiment_id: str
    model: str
    seed: int
    dataset: Optional[str] = None
    split: Optional[str] = None
    protocol: Optional[str] = None
    schema_version: Optional[str] = None
    metrics: dict = field(default_factory=dict)
    curves: dict = field(default_factory=dict)
    path: str = ""


def _numeric_metrics(raw: dict) -> dict:
    return {k: float(v) for k, v in raw.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)}


def parse_record(data: dict, path: str = "") -> Record:
    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        raise ValueError(f"missing keys {missing}")
    if not isinstance(data["metrics"], dict) or not isinstance(data.get("curves", {}), dict):
        raise ValueError("metrics and curves must be objects")
    return Record(experiment_id=str(data["experiment_id"]), model=str(data["model"]), seed=int(data["seed"]), dataset=data.get("dataset"),
                  split=data.get("split"), protocol=data.get("protocol"), schema_version=data.get("schema_version"),
                  metrics=_numeric_metrics(data["metrics"]), curves=dict(data.get("curves", {})), path=path)


def read_records(root: str) -> tuple[list[Record], list[str]]:
    """Every *.json under root that has an experiment_id key; other JSON files (plain metrics.json) are ignored."""
    records, problems = [], []
    for path in sorted(Path(root).rglob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as e:
            problems.append(f"{path}: unreadable ({e})")
            continue
        if not isinstance(data, dict) or "experiment_id" not in data:
            continue
        try:
            records.append(parse_record(data, str(path)))
        except (ValueError, TypeError) as e:
            problems.append(f"{path}: {e}")
    return records, problems


def record_from_metrics_json(path: str, experiment_id: str, model: str, seed: int, dataset: Optional[str] = None, split: Optional[str] = None) -> Record:
    """ML metrics.json nest the scores under `test`; classical ones are flat."""
    data = json.loads(Path(path).read_text())
    scores = data["test"] if isinstance(data.get("test"), dict) else data
    return Record(experiment_id=experiment_id, model=model, seed=seed, dataset=dataset, split=split, metrics=_numeric_metrics(scores), path=path)
