# Registry membership and capability checks of the standalone baselines: LODE and LOREM on every E2 set, 4G-HDNNP only where per-atom charges exist.
from __future__ import annotations

import re
import sys
from dataclasses import replace
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.experiments import registry as r
from baselines.experiments import run
from baselines.slurm import launch

E2_IDS = ("E2a", "E2b", "E2c", "E2d", "E2e", "E2f", "E2g")


def models_of(exp_id):
    return {t.model for t in r.expand(exp_id)}


def test_standalone_models_are_registered_with_their_launch_images():
    assert r.STANDALONE == ("hdnnp4g", "lode", "lorem")
    for name, image in (("hdnnp4g", "mlip-mpnn"), ("lode", "mlip-lode"), ("lorem", "mlip-lorem")):
        info = r.MODELS[name]
        assert info.family == "standalone" and info.image == image == launch.all_specs()[name].image and info.in_launch
        assert info.module == f"baselines.trainers.{name}_wrapper" and info.task == "energy_forces" and info.periodic


@pytest.mark.parametrize("exp_id", E2_IDS)
def test_lode_and_lorem_run_on_every_e2_experiment_and_hdnnp4g_only_on_e2e(exp_id):
    models = models_of(exp_id)
    assert {"lode", "lorem"} <= models and ("hdnnp4g" in models) == (exp_id == "E2e")


@pytest.mark.parametrize("exp_id", ("E1", "E2k", "E3", "E4", "E5"))
def test_other_experiments_keep_their_model_lists(exp_id):
    assert not models_of(exp_id) & set(r.STANDALONE)


def test_only_the_ko_sets_provide_atomic_charges():
    provided = {d.key for spec in r.EXPERIMENTS.values() for d in spec.datasets if r.CHARGE_LABEL in d.provides}
    assert provided == {"ko_c10", "ko_ag3", "ko_nacl", "ko_aumgo"} == {d.key for d in r.E2E_SETS}


def test_hdnnp4g_on_a_dataset_without_charges_fails_loudly():
    with pytest.raises(r.RegistryError, match="hdnnp4g.*needs atomic_charges labels.*random_charges"):
        r.check_pair(r.MODELS["hdnnp4g"], r.E2C, "E2c")
    r.EXPERIMENTS["BAD"] = replace(r.EXPERIMENTS["E2c"], models=("mace", "hdnnp4g"))
    try:
        with pytest.raises(r.RegistryError, match="needs atomic_charges"):
            r.expand("BAD")
    finally:
        del r.EXPERIMENTS["BAD"]
    for ds in r.E2E_SETS:
        assert r.check_pair(r.MODELS["hdnnp4g"], ds, "E2e").startswith("qeq")
    assert r.check_pair(r.MODELS["lode"], r.E2C, "E2c") == "ignored (charge fixed within the dataset)"
    assert r.check_pair(r.MODELS["lorem"], r.E2B, "E2b") == "ignored (no total-charge input in metatrain's lorem)"


def test_new_models_never_get_nocharge_rows_or_a_launch_gap():
    assert not any(t.model.endswith("_nocharge") and "lode" in t.model for t in r.expand("E2b"))
    for exp_id in E2_IDS:
        assert not any("launch=MISSING" in line for line in run.dry_run_lines(exp_id, r.load_manifest(), False))


def test_cutoff_sweep_keeps_the_six_baselines_and_e1_the_twelve_models():
    assert {t.model for t in r.expand("E2k")} == set(r.BASELINES)
    assert {t.model for t in r.expand("E1")} == set(r.BASELINES + r.ADDONS)


def test_readme_task_counts_equal_the_registry():
    text = (Path(__file__).resolve().parents[1] / "experiments" / "README.md").read_text()
    rows = {m.group(1): int(m.group(2)) for m in re.finditer(r"^\|[^|]*\| (E\d\w?) \|.*\| (\d+) \|$", text, re.M)}
    assert set(rows) >= {"E1", "E2a", "E2b", "E2c", "E2d", "E2e", "E2f", "E2g", "E2k", "E3", "E4", "E5"}
    assert {i: len(r.expand(i)) for i in rows} == rows
