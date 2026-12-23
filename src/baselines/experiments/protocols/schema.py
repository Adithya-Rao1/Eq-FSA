"""JSON schema shared by every protocol output (schema_version 1), with a validating writer and reader."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from typing import Any

import numpy as np

SCHEMA_VERSION = 1
PROTOCOLS = ("binding_curve", "sn2_generalization", "dipeptide", "learning_curve", "cutoff_sweep")
FILE_PREFIX = "protocol_"


class SchemaError(ValueError):
    pass


@dataclass
class ProtocolResult:
    schema_version: int
    protocol: str
    model: str
    seed: int | None
    dataset_ids: list[str]
    split: str
    metrics: dict
    details: dict = field(default_factory=dict)


def make_result(protocol: str, model: str, seed: int | None, dataset_ids: list[str], split: str, metrics: dict, details: dict | None = None) -> ProtocolResult:
    return ProtocolResult(SCHEMA_VERSION, protocol, model, seed, list(dataset_ids), split, metrics, details or {})


def to_jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_jsonable(x.tolist())
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def _check_type(name: str, value: Any, types: tuple, allow_bool: bool = False) -> None:
    if (isinstance(value, bool) and not allow_bool) or not isinstance(value, types):
        raise SchemaError(f"field {name!r} has type {type(value).__name__}, expected {'/'.join(t.__name__ for t in types)}")


def validate(raw: dict) -> ProtocolResult:
    """Raises SchemaError on a missing or unknown field, a wrong type, an unknown protocol or a non-finite number."""
    names = [f.name for f in fields(ProtocolResult)]
    missing = [n for n in names if n not in raw]
    if missing:
        raise SchemaError(f"missing fields: {missing}")
    extra = [k for k in raw if k not in names]
    if extra:
        raise SchemaError(f"unknown fields: {extra}")
    _check_type("schema_version", raw["schema_version"], (int,))
    if raw["schema_version"] != SCHEMA_VERSION:
        raise SchemaError(f"schema_version {raw['schema_version']} != {SCHEMA_VERSION}")
    if raw["protocol"] not in PROTOCOLS:
        raise SchemaError(f"unknown protocol {raw['protocol']!r}; known: {PROTOCOLS}")
    _check_type("model", raw["model"], (str,))
    if raw["seed"] is not None:
        _check_type("seed", raw["seed"], (int,))
    _check_type("dataset_ids", raw["dataset_ids"], (list,))
    if not raw["dataset_ids"] or not all(isinstance(d, str) and d for d in raw["dataset_ids"]):
        raise SchemaError("dataset_ids must be a non-empty list of non-empty strings")
    _check_type("split", raw["split"], (str,))
    _check_type("metrics", raw["metrics"], (dict,))
    _check_type("details", raw["details"], (dict,))
    if not raw["metrics"]:
        raise SchemaError("metrics is empty")
    try:
        json.dumps(raw, allow_nan=False)
    except (TypeError, ValueError) as err:
        raise SchemaError(f"not JSON-serializable with finite numbers: {err}") from err
    return ProtocolResult(**raw)


def result_path(directory: str, protocol: str, tag: str | None = None) -> str:
    return os.path.join(directory, f"{FILE_PREFIX}{protocol}{'_' + tag if tag else ''}.json")


def write_result(result: ProtocolResult, directory: str, tag: str | None = None) -> str:
    raw = to_jsonable(asdict(result))
    validate(raw)
    os.makedirs(directory, exist_ok=True)
    path = result_path(directory, result.protocol, tag)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(raw, f, indent=1, allow_nan=False)
    os.replace(tmp, path)
    return path


def read_result(path: str) -> ProtocolResult:
    with open(path) as f:
        return validate(json.load(f))
