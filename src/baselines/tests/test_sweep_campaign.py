"""phase1b_tune renders the sweep file's trials (queue and sbatch mode), and production reads the selected files without any CLI change."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

pytest.importorskip("yaml")

from baselines.slurm import campaign, hparams, sweep_jobs, sweep_select, sweeps
from baselines.slurm.launch import all_specs
from baselines.slurm.taskqueue import TaskQueue

SWEEP = sweeps.load_sweep()
BASELINES = sweep_jobs.BASELINES


def _expected(models) -> int:
    return sum(sweeps.n_trials(SWEEP, m, f) for m in models for f in SWEEP["models"][m]["families"])


def test_default_phase_renders_exactly_the_trials_of_the_six_baselines_on_every_group():
    jobs = campaign.expand_phase("phase1b_tune", sweep=SWEEP)
    assert len(jobs) == _expected(BASELINES) == 480
    assert {j.model for j in jobs} == set(BASELINES) and {j.seed for j in jobs} == {0}
    assert len({j.run_name for j in jobs}) == len(jobs) and all(j.tag.startswith("sw") for j in jobs)
    for model in BASELINES:
        for group in SWEEP["models"][model]["families"]:
            rep = SWEEP["groups"][group]["representative"]
            mine = [j for j in jobs if j.model == model and j.dataset == rep]
            assert [j.tag for j in mine] == [t for t, _ in sweeps.trials(SWEEP, model, group)], (model, group)


@pytest.mark.parametrize("model", [m for m in SWEEP["models"] if m not in BASELINES and not m.startswith("solvation_")])
def test_named_addons_and_standalone_models_render_their_trials_with_their_image(model):
    jobs = campaign.expand_phase("phase1b_tune", sweep=SWEEP, models=(model,))
    assert len(jobs) == _expected([model]) and {j.image for j in jobs} == {all_specs()[model].image}


def test_e4_heads_render_with_steps_and_need_no_export():
    jobs = campaign.expand_phase("phase1b_tune", sweep=SWEEP, datasets=("freesolv", "solvtum"))
    heads = [j for j in jobs if j.model.startswith("solvation_")]
    assert len(heads) == len(jobs) == _expected([m for m in SWEEP["models"] if m.startswith("solvation_")])
    assert all("--max-steps 1000" in j.tune_args and j.split == "random" and j.dataset in ("freesolv", "solvtum") for j in heads)
    assert len(campaign.expand_phase("phase1b_tune", sweep=SWEEP, models=("mace",), datasets=("dimer_AA",))) == sweeps.n_trials(SWEEP, "mace", "dimers")
    assert {j.model for j in campaign.expand_phase("phase1b_tune", sweep=SWEEP, models=("mace",), datasets=("freesolv",))} == {"solvation_mace"}
    assert not any(j.model.startswith("solvation_") for j in campaign.expand_phase("phase1b_tune", sweep=SWEEP, models=("mace",)))


def test_filters_only_exclude_and_tune_epochs_apply():
    only = campaign.expand_phase("phase1b_tune", sweep=SWEEP, only=("mace", "sn2"))
    assert len(only) == sweeps.n_trials(SWEEP, "mace", "sn2")
    dropped = campaign.expand_phase("phase1b_tune", sweep=SWEEP, models=("mace",), exclude=("sn2",))
    assert len(dropped) == _expected(["mace"]) - sweeps.n_trials(SWEEP, "mace", "sn2")
    assert {j.tune_epochs for j in campaign.expand_phase("phase1b_tune", sweep=SWEEP, models=("mace",), datasets=("qm9",), tune_epochs=2)} == {2}
    assert {j.tune_epochs for j in campaign.expand_phase("phase1b_tune", sweep=SWEEP, models=("mace",), datasets=("qm9",))} == {SWEEP["groups"]["qm9"]["epochs"]}


def test_e2_trials_carry_the_registry_flags_and_the_export_name_of_the_production_run():
    jobs = campaign.expand_phase("phase1b_tune", sweep=SWEEP, models=("painn",), datasets=("random_charges",))
    assert all(j.tune_args.startswith("--charge embed ") and j.export_name == "random_charges_random_80_10_10" for j in jobs)


def test_tuning_is_queued_after_exports_and_before_production():
    tune = {g: next(j for j in campaign.expand_phase("phase1b_tune", sweep=SWEEP, models=("mace",), datasets=(k,))) for g, k in (("e1", "rmd17"), ("e2", "random_charges"))}
    export = campaign.expand_phase("phase1_export")[0]
    e2_train = campaign.expand_phase("phase5_e2c", seeds=(0,))[0]
    e1_train = campaign.expand_phase("phase2_train_calibration", models=("mace",), datasets=("rmd17",), seeds=(0,))[0]
    head = next(j for j in campaign.expand_phase("phase1b_tune", sweep=SWEEP, models=("solvation_mace",)))
    e4_train = campaign.expand_phase("phase4_e4_heads", seeds=(0,))[0]
    for job in tune.values():
        assert campaign.task_priority(export) < campaign.task_priority(job) < min(campaign.task_priority(e2_train), campaign.task_priority(e1_train))
    assert campaign.task_priority(head) < campaign.task_priority(e4_train)


def test_queue_mode_renders_every_trial_as_a_task_with_its_flags(tmp_path):
    q = tmp_path / "q"
    assert campaign.main(["--phase", "phase1b_tune", "--scratch-root", "/s", "--out-dir", str(tmp_path / "c"), "--queue-dir", str(q), "--sweep-file",
                          "--models", "painn", "--datasets", "water", "dimer_CC"]) == 0
    queue = TaskQueue(str(q))
    tasks = [queue.load("pending", i) for i in queue.ids("pending")]
    assert len(tasks) == sweeps.n_trials(SWEEP, "painn", "water") + sweeps.n_trials(SWEEP, "painn", "dimers")
    assert all(t.resource == "gpu" and "phase1b_tune/" in t.marker and t.requires.endswith("/split.json") for t in tasks)
    text = Path(next(t for t in tasks if "water" in t.run_name and "sw000" in t.run_name).script).read_text()
    assert "--epochs 50" in text and "--charge embed" in text and "--lr 0.001" in text and "schnetpack_wrapper" in text


def test_sbatch_mode_renders_one_script_per_trial(tmp_path):
    assert campaign.main(["--phase", "phase1b_tune", "--scratch-root", "/s", "--out-dir", str(tmp_path), "--sweep-file", "--models", "mace_les", "--datasets", "water"]) == 0
    scripts = sorted((tmp_path / "phase1b_tune").glob("*.sbatch"))
    assert len(scripts) == sweeps.n_trials(SWEEP, "mace_les", "water")
    assert "--les-remove-self" in scripts[0].read_text() and "--epochs 50" in scripts[0].read_text()


def test_without_the_flag_the_legacy_grid_is_rendered():
    assert len(campaign.expand_phase("phase1b_tune")) == 6 * 5 * 3


def _selected(tmp_path, model, group, tag_values):
    runs = tmp_path / "runs"
    for tag, value in tag_values.items():
        key = SWEEP["groups"][group]["instances"][0]
        job = next(j for j in campaign.expand_phase("phase1b_tune", sweep=SWEEP, models=(model,), datasets=(key,)) if j.tag == tag)
        d = runs / "phase1b_tune" / job.run_name
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({"val": {"force_mae_meV_per_A": value, "energy_mae_meV": value}}))
    out = tmp_path / "selected"
    sweep_select.select(SWEEP, str(runs), str(out), log=lambda m: None)
    return out


def test_production_flags_differ_exactly_by_the_selected_flags(tmp_path):
    out = _selected(tmp_path, "mace", "rmd17", {"sw000": 50.0, "sw001": 40.0})
    selected = json.loads((out / "mace_rmd17.json").read_text())["args"]
    assert selected == dict(sweeps.trials(SWEEP, "mace", "rmd17"))["sw001"]
    job = campaign.expand_phase("phase2_train_calibration", models=("mace",), datasets=("rmd17",), seeds=(0,))[0]
    without = campaign.job_hparams(job, [hparams.DEFAULT_DIR], 7, "--seed-extra 1")
    with_file = campaign.job_hparams(job, [hparams.DEFAULT_DIR, str(out)], 7, "--seed-extra 1")
    base = hparams.load_hparams("mace", "rmd17", [hparams.DEFAULT_DIR])["args"]
    assert hparams.load_hparams("mace", "rmd17", [hparams.DEFAULT_DIR, str(out)])["args"] == {**base, **selected}
    assert with_file[0] == without[0] == 7 and with_file[1] == hparams.args_to_cli({**base, **selected}) + " --seed-extra 1"
    assert without[1] == (hparams.args_to_cli(base) + " --seed-extra 1").strip()


def test_two_instances_of_a_group_get_the_same_flags_in_production(tmp_path):
    out = _selected(tmp_path, "painn", "dimers", {"sw000": 10.0, "sw002": 5.0})
    jobs = {j.dataset: j for j in campaign.expand_phase("phase5_e2a", models=("painn",), seeds=(0,))}
    assert {"dimer_CC", "dimer_AA"} <= set(jobs)
    extras = {k: campaign.job_hparams(jobs[k], [str(out)], None, "")[1] for k in ("dimer_CC", "dimer_AA", "dimer_PA")}
    assert len(set(extras.values())) == 1 and "--lr" in extras["dimer_CC"]


def test_no_charge_rows_use_the_decision_of_their_base_model(tmp_path):
    out = _selected(tmp_path, "schnet", "sn2", {"sw000": 10.0, "sw001": 5.0})
    jobs = {j.model: j for j in campaign.expand_phase("phase5_e2b", models=("schnet", "schnet_nocharge"), seeds=(0,))}
    assert set(jobs) == {"schnet", "schnet_nocharge"}
    assert campaign.job_hparams(jobs["schnet_nocharge"], [str(out)], None, "")[1] == campaign.job_hparams(jobs["schnet"], [str(out)], None, "")[1] != ""


def test_the_registry_pairs_are_all_covered_by_the_sweep_file():
    from baselines.experiments import registry
    from baselines.slurm import e2_phases

    for exp_id in (*e2_phases.ORDER[:-1], "E4"):
        keys = {d.name: d.key for d in registry.EXPERIMENTS[exp_id].datasets}
        for t in e2_phases._registry_tasks(exp_id):
            group = sweeps.group_of(SWEEP, keys[t.dataset])
            model = t.model.removesuffix("_nocharge")
            assert group is not None and group in SWEEP["models"][model]["families"], (exp_id, t.model, keys[t.dataset])
    for inst in (i for g in SWEEP["groups"].values() for i in g["instances"]):
        assert inst in {*e2_phases.dataset_keys(), "qm9", "rmd17", "md22", "ani1x", "spice", "freesolv", "solvtum", "combined"}, inst
