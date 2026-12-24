"""Reading a run's metrics.json and the preconditions every gate shares: provenance block, clean git tree, finite numbers, train fraction."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

SECTIONS = ("val", "test")


class GateError(RuntimeError):
    """Input the gate cannot work with (missing file, unreadable JSON, unit that does not convert)."""


@dataclass
class Run:
    path: str
    metrics: dict
    refusals: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def model(self) -> str | None:
        return self.metrics.get("model")

    @property
    def dataset(self) -> str | None:
        return self.metrics.get("dataset")

    @property
    def split(self) -> str | None:
        return self.metrics.get("split") or self.metrics.get("split_kind")

    @property
    def test(self) -> dict:
        return test_section(self.metrics)

    @property
    def provenance(self) -> dict:
        return self.metrics.get("provenance") or {}

    def summary(self) -> dict:
        p = self.provenance
        cfg = p.get("config") or {}
        return {"path": self.path, "model": self.model, "dataset": self.dataset, "split": self.split, "seed": self.metrics.get("seed"),
                "n_test": self.test.get("n_structures"), "git_sha": p.get("git_sha"), "git_dirty": p.get("git_dirty"),
                "image_digest": p.get("image_digest"), "data_checksum": p.get("data_checksum"), "train_fraction": train_fraction(cfg)}


def test_section(metrics: dict) -> dict:
    """ML runs nest the scores under `test`; classical force-field runs are flat."""
    if isinstance(metrics.get("test"), dict):
        return metrics["test"]
    return metrics if str(metrics.get("model", "")).startswith("classical_") else {}


def train_fraction(config: dict) -> float:
    tf = config.get("train_fraction")
    return float(tf["train_fraction"] if isinstance(tf, dict) else tf) if tf is not None else 1.0


def metrics_path(path: str) -> str:
    return os.path.join(path, "metrics.json") if os.path.isdir(path) else path


def read_metrics_file(path: str) -> dict:
    try:
        with open(metrics_path(path)) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise GateError(f"cannot read metrics from {path}: {e}") from None
    if not isinstance(data, dict):
        raise GateError(f"{path}: metrics file is not a JSON object")
    return data


def non_finite(node, prefix: str = "") -> list[str]:
    bad = []
    if isinstance(node, dict):
        for k, v in node.items():
            bad += non_finite(v, f"{prefix}{k}.")
    elif isinstance(node, (list, tuple)):
        for i, v in enumerate(node):
            bad += non_finite(v, f"{prefix}{i}.")
    elif isinstance(node, float) and not math.isfinite(node):
        bad.append(prefix.rstrip("."))
    return bad


def provenance_problems(metrics: dict, allow_dirty: bool, require_image_digest: bool = False) -> tuple[list[str], list[str]]:
    """(refusals, warnings) from the provenance block."""
    p = metrics.get("provenance")
    if not isinstance(p, dict) or not p:
        return ["metrics.json has no provenance block"], []
    refusals, warnings = [], []
    if not p.get("git_sha"):
        refusals.append("provenance has no git_sha")
    if p.get("git_dirty") is True and not allow_dirty:
        refusals.append("provenance git_dirty is true (the run came from an uncommitted tree)")
    elif p.get("git_dirty") is None and not allow_dirty:
        refusals.append("provenance git_dirty is unknown")
    elif p.get("git_dirty") is True:
        warnings.append("git_dirty is true; allowed by --allow-dirty (local test only)")
    if not p.get("data_checksum"):
        refusals.append("provenance has no data_checksum")
    if not p.get("image_digest") or p.get("image_digest") == "UNVERIFIED-BUILD":
        (refusals if require_image_digest else warnings).append("provenance has no real image_digest")
    if train_fraction(p.get("config") or {}) < 1.0:
        refusals.append("run used --train-fraction < 1: not a reproduction of the published training set")
    return refusals, warnings


def load_run(path: str, allow_dirty: bool = False, require_image_digest: bool = False, sections: tuple = ("test",), provenance: bool = True) -> Run:
    metrics = read_metrics_file(path)
    run = Run(os.path.abspath(path), metrics)
    if provenance:
        run.refusals, run.warnings = provenance_problems(metrics, allow_dirty, require_image_digest)
    for name in sections:
        section = test_section(metrics) if name == "test" else metrics.get(name)
        if not isinstance(section, dict) or not section:
            run.refusals.append(f"metrics.json has no {name} section")
            continue
        bad = non_finite(section, f"{name}.")
        if bad:
            run.refusals.append(f"non-finite metrics: {', '.join(bad[:5])}")
    return run
