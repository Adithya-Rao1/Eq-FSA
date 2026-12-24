from __future__ import annotations

import json

import pytest

pytest.importorskip("ase")

from baselines.classical import run as crun  # noqa: E402
from baselines.repro.checks import runs  # noqa: E402
from baselines.report import aggregate  # noqa: E402
from baselines.tests.test_run_eval import Zero, _export  # noqa: E402


class StubClassical(Zero):
    graph_bonds: dict = {}
    _calcs = {"k": None}
    charge_cache_hits = 0

    def __init__(self, *a, **k):
        super().__init__()

    def prepare(self, atoms):
        atoms.calc = self
        return None

    def key_for(self, atoms):
        return "k"


def _run(tmp_path, monkeypatch, forcefield="gaff2"):
    from baselines.provenance import env_manifest

    monkeypatch.setattr(env_manifest, "_git_info", lambda *a: {"commit": "a" * 40, "dirty": False})
    _export(tmp_path)
    monkeypatch.setattr(crun, "ClassicalCalculator", StubClassical)
    out = tmp_path / "run" / "metrics.json"
    assert crun.main(["--data-dir", str(tmp_path), "--forcefield", forcefield, "--out", str(out), "--seed", "2"]) == 0
    return json.loads(out.read_text()), out


def test_classical_metrics_carry_the_provenance_block(tmp_path, monkeypatch):
    metrics, _ = _run(tmp_path, monkeypatch)
    prov = metrics["provenance"]
    assert set(prov) == {"git_sha", "git_dirty", "image_digest", "data_checksum", "config"}
    assert len(prov["git_sha"]) == 40 and len(prov["data_checksum"]) == 64
    cfg = prov["config"]
    assert cfg["forcefield"] == "gaff-2.11" and cfg["charge_method"] == "am1bcc" and cfg["seed"] == 2 and "versions" in cfg
    assert metrics["dataset"] == "rmd17:x" and metrics["seed"] == 2 and "versions" in metrics["environment"]


def test_gate_loader_accepts_a_classical_run_with_the_block(tmp_path, monkeypatch):
    _, out = _run(tmp_path, monkeypatch, "openff")
    run = runs.load_run(str(out), allow_dirty=True)
    assert run.refusals == [] and run.test["n_structures"] == 4 and run.summary()["git_sha"]


def test_old_classical_file_without_the_block_still_loads(tmp_path):
    old = tmp_path / "metrics.json"
    old.write_text(json.dumps({"model": "classical_gaff2", "forcefield": "gaff-2.11", "n_structures": 5, "energy_relative_mae_meV": 1.0}))
    assert runs.load_run(str(old), provenance=False).refusals == []
    assert runs.load_run(str(old)).refusals == ["metrics.json has no provenance block"]
    assert runs.read_metrics_file(str(old))["n_structures"] == 5


def test_aggregate_reads_old_and_new_classical_files(tmp_path, monkeypatch):
    new, _ = _run(tmp_path / "e", monkeypatch)
    flat = {"model": "classical_gaff2", "n_structures": 3, "energy_relative_mae_meV": 1.0}
    for name, data in (("gaff2", new), ("openff", flat)):
        d = tmp_path / "runs" / "phase3_classical" / f"{name}_rmd17-aspirin_rmd17_split_0_val50_s0"
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps(data))
    rows, problems = aggregate.collect(str(tmp_path / "runs"))
    print(rows, problems)
    assert len(rows) == 2 and problems == []
    assert {r["git_sha"] is not None for r in rows} == {True, False}
