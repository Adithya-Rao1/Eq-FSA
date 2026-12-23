"""Registry: task counts equal models x datasets x seeds x sweep points, and bad ids, models and combinations fail loudly."""
from __future__ import annotations

import copy
import sys
from dataclasses import replace
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.experiments import registry as r
from baselines.slurm import campaign
from baselines.slurm.taskqueue import Task

SEEDS = 5
N_BASE, N_ADDON, N_NOCHARGE, N_SOLV = 6, 6, 2, 6


def n(exp_id):
    return len(r.expand(exp_id))


def test_seeds_are_the_campaign_seeds():
    assert r.SEEDS == campaign.DEFAULT_SEEDS and len(r.SEEDS) == SEEDS


def test_counts_by_hand():
    assert n("E2c") == (N_BASE + N_ADDON) * 1 * SEEDS == 60
    assert n("E2g") == (N_BASE + N_ADDON) * 1 * SEEDS == 60
    assert n("E4") == N_SOLV * (2 + 3 + 3) * SEEDS == 240
    assert n("E2k") == N_BASE * 4 * SEEDS * 4 == 480  # E2c, E2d, water, water_rpbe x 4 cutoffs
    assert n("E2b") == (N_BASE + N_ADDON + N_NOCHARGE) * 1 * SEEDS == 70
    assert n("E2a") == (N_BASE + N_ADDON) * 6 * SEEDS == 360
    assert n("E2e") == (N_BASE + N_ADDON + N_NOCHARGE) * 3 * SEEDS + (N_BASE + N_ADDON) * 1 * SEEDS == 270
    assert n("E2f") == (N_BASE + N_ADDON) * 2 * SEEDS * 4 == 480
    assert n("E1") == N_ADDON * (10 + 7 + 1 + 1 + 1) * SEEDS == 600


def test_every_id_expands_and_deferred_are_flagged():
    for exp_id, spec in r.EXPERIMENTS.items():
        tasks = r.expand(exp_id)
        assert all(t.deferred == spec.deferred for t in tasks)
        assert len({t.task_id for t in tasks}) == len(tasks)
    assert r.EXPERIMENTS["E3"].deferred and r.EXPERIMENTS["E5"].deferred and not r.EXPERIMENTS["E4"].deferred


def test_cutoff_sweep_sets_the_model_flag():
    tasks = r.expand("E2k")
    assert {dict(t.sweep)["cutoff"] for t in tasks} == set(r.CUTOFFS)
    mace = next(t for t in tasks if t.model == "mace" and dict(t.sweep)["cutoff"] == 4.5)
    schnet = next(t for t in tasks if t.model == "schnet" and dict(t.sweep)["cutoff"] == 4.5)
    assert "--r-max 4.5" in mace.extra_args and "--cutoff 4.5" in schnet.extra_args


def test_charge_handling_is_stated_and_nocharge_rows_only_where_charge_varies():
    sn2 = r.expand("E2b")
    by_model = {t.model: t.charge_handling for t in sn2}
    assert by_model["schnet"] == "embed" and by_model["painn_nocharge"] == "none"
    assert by_model["mace"].startswith("ignored (MACE 0.3.9")
    assert not any(t.model.endswith("_nocharge") for t in r.expand("E2c"))


def test_unknown_id_and_dropped_ids_fail():
    with pytest.raises(r.RegistryError, match="unknown experiment id 'E9'"):
        r.get_experiment("E9")
    with pytest.raises(r.RegistryError, match="E2h.*dropped"):
        r.get_experiment("E2h")


def test_unknown_model_fails():
    bad = replace(r.EXPERIMENTS["E2c"], models=("mace", "nope"))
    r.EXPERIMENTS["BAD"] = bad
    try:
        with pytest.raises(r.RegistryError, match="unknown model 'nope'"):
            r.expand("BAD")
    finally:
        del r.EXPERIMENTS["BAD"]


def test_model_that_cannot_do_the_dataset_fails():
    solv = r.MODELS["mace_solv"]
    with pytest.raises(r.RegistryError, match="predicts scalar"):
        r.check_pair(solv, r.E2C, "X")
    with pytest.raises(r.RegistryError, match="periodic"):
        r.check_pair(replace(r.MODELS["mace"], periodic=False), r.E2D, "X")
    with pytest.raises(r.RegistryError, match="predicts energy_forces"):
        r.check_pair(r.MODELS["mace"], r.E4_SETS[0], "X")


def test_dataset_without_manifest_entry_is_rejected():
    manifest = copy.deepcopy(r.load_manifest())
    manifest["entries"] = [e for e in manifest["entries"] if e["id"] != "E2c"]
    with pytest.raises(r.RegistryError, match="random_charges.*not found in the data manifest"):
        r.expand("E2c", manifest)
    assert r.expand("E2d", manifest)


def test_manifest_id_without_paths_is_rejected():
    with pytest.raises(r.RegistryError, match="lists no paths"):
        r.check_manifest(replace(r.E2C, manifest_paths=()), r.load_manifest())


def test_every_manifest_dataset_has_entries():
    manifest = r.load_manifest()
    for spec in r.EXPERIMENTS.values():
        for ds in spec.datasets:
            r.check_manifest(ds, manifest)


def test_queue_task_record():
    t = r.expand("E4")[0]
    task = t.to_queue_task("/s/run.sh", "/s/run.log")
    assert isinstance(task, Task) and task.resource == "gpu" and task.phase == "E4"
    assert task.meta["model"] == t.model and task.meta["extra_args"].startswith("--dataset freesolv")
    assert Task.from_json(task.to_json()) == task


def test_launch_gap_is_visible():
    assert r.MODELS["mace"].in_launch and not r.MODELS["mace_les"].in_launch and not r.MODELS["mace_solv"].in_launch
