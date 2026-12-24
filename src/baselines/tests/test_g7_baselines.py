"""The stored G7 baselines: 12 complete metrics files (six models x QM9 and rMD17 aspirin), each listed in the manifest with its checksum."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from baselines.repro.checks.runs import load_run
from baselines.repro.checks.specs import G7_KEYS

DIR = Path(__file__).resolve().parents[1] / "repro" / "g7_baselines"
MODELS = ("schnet", "painn", "nequip", "allegro", "mace", "equiformerv2")
DATASETS = {"qm9": ("qm9", "gilmer_110k_10k_rest"), "rmd17-aspirin": ("rmd17:aspirin", "rmd17_split_0_val50")}
PAIRS = [(m, d) for m in MODELS for d in DATASETS]
MANIFEST = json.loads((DIR / "manifest.json").read_text()) if (DIR / "manifest.json").exists() else {}


def test_there_are_exactly_twelve_baseline_files_and_a_readme():
    assert sorted(p.name for p in DIR.glob("*.json") if p.name != "manifest.json") == sorted(f"{m}_{d}.json" for m, d in PAIRS)
    assert (DIR / "README.md").is_file()


def test_manifest_records_the_producing_code_seed_epochs_host_and_date():
    assert {"commit", "seed", "epochs", "host_gpu", "date", "venvs", "commands", "files"} <= set(MANIFEST)
    assert len(MANIFEST["commit"]) == 40 and MANIFEST["seed"] == 0 and MANIFEST["epochs"] >= 1
    assert MANIFEST["host_gpu"] and MANIFEST["date"] and set(MANIFEST["venvs"]) >= {"mlip-legacy", "mlip-mpnn", "mlip-transformer"}


@pytest.mark.parametrize("model,dataset", PAIRS)
def test_baseline_file_is_complete_finite_clean_and_in_the_manifest(model, dataset):
    path = DIR / f"{model}_{dataset}.json"
    entry = MANIFEST["files"][path.name]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], "file changed after it was recorded"
    run = load_run(str(path))
    assert run.refusals == [], run.refusals
    name, split = DATASETS[dataset]
    assert (run.model, run.dataset, run.split) == (model, name, split)
    p = run.provenance
    assert p["git_dirty"] is False and p["git_sha"] == MANIFEST["commit"] and p["data_checksum"]
    assert run.metrics["seed"] == MANIFEST["seed"]
    keys = {k for k in G7_KEYS if k in run.test}
    assert "energy_mae_meV_per_atom" in keys and ("force_mae_meV_per_A" in keys) == (dataset != "qm9")
    assert all(run.test[k] > 0 for k in keys)
