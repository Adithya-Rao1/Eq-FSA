# Standalone long-range baselines (4G-HDNNP, LODE, LOREM) in the campaign: specs, rendered scripts, queue tasks, output rules, grids, estimates; nothing is submitted or trained.
from __future__ import annotations

import json
import os
import shlex
import stat
import subprocess
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.slurm import campaign, check_outputs, estimate, hparams, launch, output_rules, standalone_grids, tuning, standalone
from baselines.slurm.campaign import job_layout
from baselines.slurm.taskqueue import TaskQueue
from baselines.slurm.worker import Worker

SCRATCH = "/home/fakeuser/scratch"
REPO = f"{SCRATCH}/Eq-FSA"
MODELS = ("hdnnp4g", "lode", "lorem")
IMAGES = {"hdnnp4g": "mlip-mpnn", "lode": "mlip-lode", "lorem": "mlip-lorem"}
FINALS = {"hdnnp4g": ["model.pt", "TRAIN_DONE"], "lode": ["lode.pt", "TRAIN_DONE"], "lorem": ["model.pt", "TRAIN_DONE"]}
METRICS = {"val": {"energy_mae_meV": 1.0}, "test": {"energy_mae_meV": 2.0, "force_mae_meV_per_A": 3.0}}
PROVENANCE = {"git_sha": "abc", "git_dirty": False, "image_digest": "sha256:x", "data_checksum": "d", "config": {}}


def _job(model, phase="phase2_train_calibration", dataset="rmd17"):
    return campaign.expand_phase(phase, (0,), models=(model,), datasets=(dataset,))[0]


def _bash_ok(tmp_path, script):
    path = tmp_path / "job.sh"
    path.write_text(script)
    return subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True).returncode == 0


def test_base_and_addon_sets_are_untouched_and_standalone_models_are_opt_in():
    assert set(launch.MODEL_SPECS) == {"schnet", "painn", "nequip", "allegro", "mace", "equiformerv2"}
    assert set(MODELS) == set(standalone.STANDALONE_SPECS) <= set(launch.all_specs())
    assert {j.model for j in campaign.expand_phase("phase2_train_spice")} == set(launch.MODEL_SPECS)
    assert {j.model for j in campaign.expand_phase("phase2_train_spice", models=("lode", "mace"))} == {"lode", "mace"}
    assert not {j.model for j in campaign.expand_phase("phase1b_tune", datasets=("rmd17",))} & set(MODELS)


@pytest.mark.parametrize("model", MODELS)
def test_specs_name_the_wrapper_module_and_the_image(model):
    spec = launch.all_specs()[model]
    assert spec.image == IMAGES[model] and spec.module == f"baselines.trainers.{model}_wrapper" and spec.takes_model_flag is False
    assert spec.eval_module == "baselines.evaluation.run_eval"
    assert (Path(__file__).resolve().parents[1] / "containers" / f"{spec.image}.def").is_file()


@pytest.mark.parametrize("model", MODELS)
def test_script_trains_with_the_wrapper_and_evaluates_with_run_eval(model, tmp_path):
    job = _job(model)
    assert job.image == IMAGES[model]
    script = campaign.render_job(job, SCRATCH, REPO, 2, "--lr 0.001", None)
    assert f"python -m baselines.trainers.{model}_wrapper --data-dir" in script and "--epochs 2 --lr 0.001" in script
    assert f"python -m baselines.evaluation.run_eval --model {model} " in script and "metrics.json" in script
    assert "--model " + model not in script.split("run_eval")[0]
    assert "#SBATCH --mem=" in script and "--gres=gpu:1" in script and "$TPL_" not in script
    assert f"{SCRATCH}/{IMAGES[model]}.sif" in script and _bash_ok(tmp_path, script)


@pytest.mark.parametrize("model", MODELS)
def test_resource_class_and_walltime_are_the_marked_placeholders(model):
    script = campaign.render_job(_job(model), SCRATCH, REPO, 1, "", None)
    res = standalone.STANDALONE_RESOURCES[model]
    assert f"#SBATCH --time={res['time']}" in script and f"#SBATCH --cpus-per-task={res['cpus_per_task']}" in script and f"#SBATCH --mem={res['mem']}" in script
    assert "#SBATCH --time=7-" not in script and standalone.walltime("mace") is None and standalone.walltime("-") is None
    assert "--time=01:00:00" in campaign.render_job(_job(model), SCRATCH, REPO, 1, "", "01:00:00")  # --time still wins
    assert "PLACEHOLDER" in Path(standalone.__file__).read_text()


@pytest.mark.parametrize("model", MODELS)
def test_standalone_runs_in_every_train_phase_family_when_named(model):
    for phase, families in campaign.TRAIN_PHASE_DATASETS.items():
        jobs = campaign.expand_phase(phase, models=(model,))
        assert jobs and {j.family for j in jobs} == set(families) and {j.model for j in jobs} == {model}
        assert len({j.run_name for j in jobs}) == len(jobs)


def test_smoke_phase_adds_the_images_of_named_standalone_models_only():
    assert [j.image for j in campaign.expand_phase("phase0_smoke", all_images=False)] == list(launch.SMOKE_IMAGES)
    named = [j.image for j in campaign.expand_phase("phase0_smoke", models=("lode", "lorem", "hdnnp4g"))]
    assert named == [*launch.SMOKE_IMAGES, "mlip-lode", "mlip-lorem"]
    for image in standalone.NEW_IMAGES:
        assert "baselines.trainers." in launch.smoke_commands(image)[0]


def test_queue_tasks_need_the_export_and_run_through_a_real_worker_with_a_fake_container(tmp_path, monkeypatch):
    scratch, qdir = tmp_path / "scratch", tmp_path / "q"
    fake = tmp_path / "bin"
    fake.mkdir()
    exe = fake / "apptainer"
    exe.write_text('#!/bin/bash\necho "$*" >> "$FAKE_LOG"\nprev=""; for a in "$@"; do [[ "$prev" == "--out" ]] && target="$a"; prev="$a"; done\n'
                   'case "$*" in *baselines.evaluation.run_eval*) mkdir -p "$(dirname "$target")"; echo "{}" > "$target";; esac\n')
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "fake.log"))
    export = scratch / "exports" / "ani1x_ani1x_group_n100000"
    export.mkdir(parents=True)
    (export / "split.json").write_text("{}")
    assert campaign.main(["--phase", "phase2_train_ani1x", "--models", *MODELS, "--seeds", "0", "--scratch-root", str(scratch), "--queue-dir", str(qdir),
                          "--out-dir", str(tmp_path / "c")]) == 0
    q = TaskQueue(str(qdir))
    tasks = [q.load("pending", i) for i in q.ids("pending")]
    assert sorted(t.meta["model"] for t in tasks) == sorted(MODELS) and {t.resource for t in tasks} == {"gpu"}
    assert {t.requires for t in tasks} == {f"{scratch}/exports/ani1x_ani1x_group_n100000/split.json"}
    Worker(q, "gpu", ["0"], "local.t", poll_s=0.05, heartbeat_s=0.05, idle_exit_s=1.0, log=lambda m: None).run()
    assert q.counts() == {"pending": 0, "running": 0, "done": 3, "failed": 0}
    text = (tmp_path / "fake.log").read_text()
    for model in MODELS:
        assert f"baselines.trainers.{model}_wrapper" in text and f"baselines.evaluation.run_eval --model {model}" in text


def _populate(model, scratch, with_provenance=True, with_final=True):
    job = _job(model)
    run = Path(job_layout(job, scratch)[1])
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps({**METRICS, **({"provenance": PROVENANCE} if with_provenance else {})}))
    if with_final:
        for name in FINALS[model]:
            (run / name).write_text("x")
    return job, run


def test_final_files_agree_with_the_wrappers():
    assert {m: output_rules.final_files(m) for m in MODELS} == FINALS
    pytest.importorskip("torch")
    from baselines.trainers import hdnnp4g_wrapper as hd, lode_wrapper as lo, lorem_wrapper as lm

    assert FINALS["hdnnp4g"] == [hd.MODEL_FILE, hd.TRAIN_DONE] and FINALS["lode"] == [lo.MODEL_FILE, lo.TRAIN_DONE]
    assert FINALS["lorem"] == [lm.MODEL_FILE, lm.TRAIN_DONE] and output_rules.TRAIN_DONE == hd.TRAIN_DONE == lo.TRAIN_DONE == lm.TRAIN_DONE
    assert output_rules.final_files("mace") == [] and output_rules.final_files("mace_les") == ["mace_les.model"]


@pytest.mark.parametrize("model", MODELS)
def test_complete_run_passes_and_each_missing_piece_is_named(model, tmp_path):
    scratch = str(tmp_path)
    job, run = _populate(model, scratch)
    assert check_outputs.check_job(job, scratch) == []
    for name in FINALS[model]:
        (run / name).unlink()
        assert check_outputs.check_job(job, scratch) == [f"missing {name}"]
        (run / name).write_text("x")
    (run / "metrics.json").write_text(json.dumps(METRICS))
    assert check_outputs.check_job(job, scratch) == ["metrics.json has no provenance block"]
    (run / "metrics.json").write_text(json.dumps({**METRICS, "provenance": {"git_sha": "abc"}}))
    assert check_outputs.check_job(job, scratch) == ["provenance lacks image_digest", "provenance lacks data_checksum", "provenance lacks config"]
    (run / "metrics.json").unlink()
    assert check_outputs.check_job(job, scratch) == ["missing metrics.json"]


@pytest.mark.parametrize("model", MODELS)
def test_every_grid_flag_is_accepted_by_the_real_wrapper_parser(model):
    pytest.importorskip("torch")
    import importlib

    parser = importlib.import_module(f"baselines.trainers.{model}_wrapper").build_parser()
    for scope in ("short", "full"):
        for _, args in tuning.grid(model, "rmd17", scope):
            argv = ["--data-dir", "/d", "--run-dir", "/r", *shlex.split(hparams.args_to_cli(args)), "--epochs", "3"]
            parsed = parser.parse_args(argv)
            for flag, value in args.items():
                assert getattr(parsed, flag.lstrip("-").replace("-", "_")) == (value if flag != "--hidden" else value), flag
    dest = lambda flag: flag.lstrip("-").replace("-", "_")  # noqa: E731
    for _, flag, default, _alts in standalone_grids.AXES[model]:
        assert parser.get_default(dest(flag)) == default, flag
    assert parser.get_default("lr") == tuning.DEFAULT_LR[model]
    energy_flag, energy_default = tuning.ENERGY_FLAG[model]
    assert parser.get_default(dest(energy_flag)) == energy_default
    assert parser.get_default("batch_size") == standalone_grids.BATCH_SIZE[model]


@pytest.mark.parametrize("model", MODELS)
def test_grid_sizes_tags_and_selection(model, tmp_path):
    n_axis = sum(len(alts) for *_, alts in standalone_grids.AXES[model])
    short, full = tuning.grid(model, "rmd17", "short"), tuning.grid(model, "rmd17", "full")
    assert len(short) == 3 + n_axis and len(full) == 8 + n_axis + 2 and tuning.grid(model, "rmd17", "none") == []
    assert short[0][1] == {"--lr": pytest.approx(1e-3)} and len(tuning.grid(model, "qm9", "full")) == 4 + n_axis + 2
    for grid in (short, full):
        tags = [t for t, _ in grid]
        assert len(set(tags)) == len(tags) and not any("_" in t.replace("_e", "", 1) for t in tags)
    jobs = campaign.expand_phase("phase1b_tune", models=(model,), datasets=("rmd17",), tune_scope="short")
    assert len(jobs) == len(short) and all(j.tune_epochs == 3 for j in jobs)
    flag, _, alt = next((f, d, a[0]) for _, f, d, a in standalone_grids.AXES[model])
    best = next(j for j in jobs if j.tune_args == f"{flag} {alt[1]}")
    for i, job in enumerate(jobs):
        run = tmp_path / "runs" / "phase1b_tune" / job.run_name
        run.mkdir(parents=True)
        (run / "metrics.json").write_text(json.dumps({"val": {"force_mae_meV_per_A": 1.0 if job is best else 10.0 + i}, "test": {}}))
    written = tuning.select(str(tmp_path / "runs"), "short", str(tmp_path / "tuned"), log=lambda m: None)
    assert list(written) == [f"{model}_rmd17.json"]
    assert hparams.load_hparams(model, "rmd17", [str(tmp_path / "tuned")])["args"] == {flag: alt[1]}


def test_grid_points_are_absent_for_other_models_and_batch_sizes_only_in_the_full_scope():
    assert standalone_grids.points("mace", "short") == [] and standalone_grids.points("lode", "none") == []
    assert dict(standalone_grids.points("lode", "full"))["bs8"] == {"--batch-size": 8} and "bs8" not in dict(standalone_grids.points("lode", "short"))
    assert dict(standalone_grids.points("hdnnp4g", "short"))["hid30x30"] == {"--hidden": "30,30"}
    assert dict(standalone_grids.points("lorem", "short"))["cut6"] == {"--cutoff": 6.0}


def test_estimate_lists_standalone_timings_as_placeholders():
    timings = estimate.placeholder_timings(estimate.EPOCH_MINUTES)
    assert timings[("lode", "qm9")] == pytest.approx(0.6 * 110.0) and timings[("hdnnp4g", "rmd17")] == pytest.approx(0.95)
    assert all((m, f) in timings for m in MODELS for f in estimate.INSTANCES)
    text = estimate.render(estimate.estimate({"qm9": 10}, 1, 1, timings, models=("lorem", "mace")), 1)
    assert "lorem*" in text and "guessed minutes per 1000 training frames" in text and "NOT INCLUDED" in text


def test_hdnnp4g_training_command_requests_cuda_and_others_do_not():
    from baselines.slurm.launch import train_commands

    def train_line(model):
        return next(c for c in train_commands(model, "/e", "/r", 0, 1) if f"baselines.trainers.{model}_wrapper" in c)

    assert "--device cuda" in train_line("hdnnp4g")
    assert "--device" not in train_line("lode") and "--device" not in train_line("lorem")
