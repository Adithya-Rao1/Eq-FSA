from __future__ import annotations

import json
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.slurm import campaign, hparams, tuning
from baselines.slurm.launch import MODEL_SPECS


def test_grid_starts_at_the_default_and_sizes_follow_the_scope():
    for model in MODEL_SPECS:
        short, full = tuning.grid(model, "rmd17", "short"), tuning.grid(model, "rmd17", "full")
        assert len(short) == 3 and len(full) == 8 and tuning.grid(model, "rmd17", "none") == []
        assert short[0][1]["--lr"] == pytest.approx(tuning.DEFAULT_LR[model]) and full[0][1]["--lr"] == pytest.approx(tuning.DEFAULT_LR[model])
        assert len({t for t, _ in full}) == 8
    assert len(tuning.grid("mace", "qm9", "full")) == 4                        # energy-only: no force term to balance
    with pytest.raises(ValueError):
        tuning.grid("mace", "rmd17", "huge")


def test_every_flag_in_the_grid_is_one_the_wrappers_accept():
    from baselines.trainers import fairchem_wrapper, mace_wrapper, nequip_wrapper, schnetpack_wrapper

    parsers = {"schnet": schnetpack_wrapper, "painn": schnetpack_wrapper, "nequip": nequip_wrapper, "allegro": nequip_wrapper,
               "mace": mace_wrapper, "equiformerv2": fairchem_wrapper}
    for model, mod in parsers.items():
        flags = {a for act in mod.build_parser()._actions for a in act.option_strings}
        for _, args in tuning.grid(model, "md22", "full"):
            assert set(args) <= flags, (model, set(args) - flags)


def test_phase_expands_one_representative_instance_with_seed_zero_and_distinct_runs():
    jobs = campaign.expand_phase("phase1b_tune", tune_scope="short")
    assert len(jobs) == 6 * 5 * 3 and {j.seed for j in jobs} == {0}
    assert {j.dataset for j in jobs} == {"qm9", "rmd17:aspirin", "md22:Ac-Ala3-NHMe", "ani1x", "spice"}
    assert len({j.run_name for j in jobs}) == len(jobs) and all("_tune-" in j.run_name for j in jobs)
    assert all(j.tune_epochs == 3 for j in jobs) and campaign.expand_phase("phase1b_tune", tune_epochs=7)[0].tune_epochs == 7
    assert campaign.expand_phase("phase1b_tune", tune_scope="none") == []
    mace_aspirin = [j for j in jobs if j.model == "mace" and j.family == "rmd17"]
    assert [j.tune_args for j in mace_aspirin][0].startswith("--lr 0.01")


def test_tuning_jobs_ignore_hparams_files_and_run_before_production(tmp_path):
    (tmp_path / "mace.json").write_text(json.dumps({"epochs": 500, "args": {"--lr": 0.5}}))
    job = next(j for j in campaign.expand_phase("phase1b_tune") if j.model == "mace")
    epochs, extra = campaign.job_hparams(job, [str(tmp_path)], None, "")
    assert epochs == 3 and "--lr 0.5" not in extra and extra.startswith("--lr ")
    prod = campaign.expand_phase("phase2_train_calibration", models=("mace",), datasets=("rmd17",), seeds=(0,))[0]
    assert campaign.task_priority(job) < campaign.task_priority(prod)
    assert campaign.task_priority(campaign.expand_phase("phase1_export")[0]) < campaign.task_priority(job)


def _tune_run(runs, model, export, tag, val_force, test_force=1.0, val_energy=1.0):
    d = runs / "phase1b_tune" / f"{model}_{export}_tune-{tag}_s0"
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"val": {"force_mae_meV_per_A": val_force, "energy_mae_meV": val_energy},
                                                "test": {"force_mae_meV_per_A": test_force, "energy_mae_meV": 0.0}}))


def test_selection_uses_validation_error_not_test_and_writes_loadable_hparams(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "tuned"
    export = "rmd17-aspirin_rmd17_split_0_val50"
    _tune_run(runs, "mace", export, "lr0p01", val_force=50.0, test_force=1.0)       # best on test, but not on validation
    _tune_run(runs, "mace", export, "lr0p005", val_force=40.0, test_force=99.0)
    _tune_run(runs, "mace", export, "lr0p02", val_force=60.0)
    _tune_run(runs, "schnet", "qm9_gilmer_110k_10k_rest", "lr0p001", val_force=0.0, val_energy=300.0)
    _tune_run(runs, "schnet", "qm9_gilmer_110k_10k_rest", "lr0p002", val_force=0.0, val_energy=200.0)
    written = tuning.select(str(runs), "short", str(out), production_epochs=300, log=lambda m: None)
    assert sorted(written) == ["mace_rmd17.json", "schnet_qm9.json"]
    assert written["mace_rmd17.json"]["args"] == {"--lr": pytest.approx(0.005)} and written["mace_rmd17.json"]["epochs"] == 300
    assert written["schnet_qm9.json"]["args"]["--lr"] == pytest.approx(0.002)
    merged = hparams.load_hparams("mace", "rmd17", [str(out)])
    assert merged["epochs"] == 300 and merged["args"]["--lr"] == pytest.approx(0.005)


def test_unfinished_unknown_and_missing_runs_are_skipped(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "tuned"
    _tune_run(runs, "mace", "rmd17-aspirin_rmd17_split_0_val50", "lr123", val_force=1.0)
    (runs / "phase1b_tune" / "mace_rmd17-aspirin_rmd17_split_0_val50_tune-lr0p01_s0").mkdir(parents=True)
    msgs = []
    assert tuning.select(str(runs), "short", str(out), log=msgs.append) == {} and any("not in the short grid" in m for m in msgs)


def test_aggregate_ignores_tuning_runs(tmp_path):
    from baselines.report import aggregate
    _tune_run(tmp_path / "runs", "mace", "rmd17-aspirin_rmd17_split_0_val50", "lr0p01", 1.0)
    assert aggregate.collect(str(tmp_path / "runs")) == ([], [])


def test_tune_phase_goes_through_queue_mode_with_its_own_flags_and_epochs(tmp_path):
    from baselines.slurm.taskqueue import TaskQueue

    q = tmp_path / "q"
    assert campaign.main(["--phase", "phase1b_tune", "--scratch-root", "/s", "--out-dir", str(tmp_path / "c"), "--queue-dir", str(q),
                          "--models", "mace", "--datasets", "rmd17", "--tune-scope", "short", "--tune-epochs", "2"]) == 0
    tq = TaskQueue(str(q))
    tasks = [tq.load("pending", i) for i in tq.ids("pending")]
    assert len(tasks) == 3 and all(t.resource == "gpu" and "phase1b_tune/" in t.marker for t in tasks)
    text = Path(tasks[0].script).read_text()
    assert "--epochs 2" in text and "--lr " in text and "mace_wrapper" in text
