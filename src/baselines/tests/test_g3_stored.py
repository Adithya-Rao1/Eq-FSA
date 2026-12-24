# The committed G3 stored evaluations: each stored file and its calculator-path run file pass the gate's exact check, are clean and carry the CACE commit and checkpoint hash.
from __future__ import annotations

import json
from pathlib import Path

import pytest

from baselines.repro import gate
from baselines.repro.checks.rules import PASS

STORED = Path(__file__).resolve().parents[1] / "repro" / "g3_stored"
RECIPES = sorted(p.name[: -len(".stored.json")] for p in STORED.glob("*.stored.json"))
CACE_COMMITS = {"dimer": "459e226", "nacl": "f6f6afd", "carbon_chain": "f6f6afd", "aumgo": "f6f6afd"}


def test_the_stored_evaluations_exist():
    assert {"dimer_CC", "dimer_AA_sr", "nacl"} <= set(RECIPES)


@pytest.mark.parametrize("recipe", RECIPES)
def test_gate_eval_passes_and_provenance_is_complete(recipe):
    stored, run = STORED / f"{recipe}.stored.json", STORED / f"{recipe}.run.json"
    report = gate.run_gate("G3", str(run), reference_metrics=str(stored), mode="eval")
    assert report["verdict"] == PASS, report["checks"][0]["reasons"]
    for path, expected in ((stored, "EvaluateTask"), (run, "CACECalculator")):
        data = json.loads(path.read_text())
        config = data["provenance"]["config"]
        assert config["path"] == expected and len(config["checkpoint_sha256"]) == 64 and config["cace_dirty"] is False
        assert config["cace_commit"].startswith(next(v for k, v in CACE_COMMITS.items() if recipe.startswith(k)))
        assert data["provenance"]["image_digest"] is None and data["provenance"]["git_dirty"] is False
        assert "/home/" not in path.read_text()
