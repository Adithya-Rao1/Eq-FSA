from __future__ import annotations

import json

import pytest

pytest.importorskip("ase")

from baselines.evaluation import run_eval  # noqa: E402
from baselines.tests.test_run_eval import Zero, _export  # noqa: E402


def test_metrics_carry_a_provenance_block(tmp_path, monkeypatch):
    _export(tmp_path)
    monkeypatch.setattr(run_eval, "build_calculator", lambda *a: Zero())
    out = tmp_path / "run" / "metrics.json"
    run_eval.evaluate_run("mace", str(tmp_path), str(tmp_path / "run"), "cpu", seed=3, out_path=str(out))
    prov = json.loads(out.read_text())["provenance"]
    print(json.dumps(prov, indent=1))
    assert set(prov) == {"git_sha", "git_dirty", "image_digest", "data_checksum", "config"}
    assert len(prov["git_sha"]) == 40 and len(prov["data_checksum"]) == 64
    assert prov["image_digest"] is None or isinstance(prov["image_digest"], str)
    assert prov["config"]["model"] == "mace" and prov["config"]["seed"] == 3
    (tmp_path / "test.xyz").write_text((tmp_path / "test.xyz").read_text() + "\n")
    record = json.loads((tmp_path / "split.json").read_text())
    assert run_eval.data_checksum(str(tmp_path), record) != prov["data_checksum"]
