# Schema validator, writer and reader: a missing, unknown or malformed field is rejected and the JSON lands next to metrics.json.
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import copy
import json

import numpy as np
import pytest

from baselines.experiments.protocols import schema


def _result(**kw):
    base = dict(protocol="dipeptide", model="mace", seed=3, dataset_ids=["e2g"], split="test", metrics={"mae": np.float64(1.5), "n": np.int64(2)}, details={"a": np.arange(2)})
    base.update(kw)
    return schema.make_result(**base)


def test_write_lands_next_to_metrics_and_round_trips(tmp_path):
    (tmp_path / "metrics.json").write_text("{}")
    path = schema.write_result(_result(), str(tmp_path))
    assert Path(path).parent == tmp_path and Path(path).name == "protocol_dipeptide.json"
    raw = json.loads(Path(path).read_text())
    assert raw["schema_version"] == schema.SCHEMA_VERSION and raw["metrics"] == {"mae": 1.5, "n": 2} and raw["details"] == {"a": [0, 1]}
    back = schema.read_result(path)
    assert back.model == "mace" and back.seed == 3 and back.dataset_ids == ["e2g"]


def test_tag_changes_the_file_name(tmp_path):
    path = schema.write_result(_result(protocol="binding_curve"), str(tmp_path), tag="CC")
    assert Path(path).name == "protocol_binding_curve_CC.json"


@pytest.mark.parametrize("field", ["schema_version", "protocol", "model", "seed", "dataset_ids", "split", "metrics", "details"])
def test_validator_rejects_each_missing_field(field):
    from dataclasses import asdict

    raw = schema.to_jsonable(asdict(_result()))
    del raw[field]
    with pytest.raises(schema.SchemaError, match="missing"):
        schema.validate(raw)


def _raw():
    from dataclasses import asdict

    return copy.deepcopy(schema.to_jsonable(asdict(_result())))


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.update(protocol="nope"), "unknown protocol"),
    (lambda r: r.update(extra=1), "unknown fields"),
    (lambda r: r.update(schema_version=99), "schema_version"),
    (lambda r: r.update(seed=True), "seed"),
    (lambda r: r.update(dataset_ids=[]), "dataset_ids"),
    (lambda r: r.update(metrics={}), "empty"),
    (lambda r: r.update(metrics={"x": float("nan")}), "finite"),
    (lambda r: r.update(model=5), "model"),
])
def test_validator_rejects_malformed(mutate, match):
    raw = _raw()
    mutate(raw)
    with pytest.raises(schema.SchemaError, match=match):
        schema.validate(raw)


def test_writer_refuses_an_invalid_result(tmp_path):
    with pytest.raises(schema.SchemaError):
        schema.write_result(_result(dataset_ids=[]), str(tmp_path))
    assert list(tmp_path.iterdir()) == []
