# Add-on (LES, RSA, Ewald-MP) and E4 solvation-head model names in the campaign: specs, rendered scripts, queue tasks; nothing is submitted or trained.
from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.slurm import campaign, launch, addons
from baselines.slurm.taskqueue import TaskQueue
from baselines.slurm.worker import Worker

SCRATCH = "/home/fakeuser/scratch"
REPO = f"{SCRATCH}/Eq-FSA"
ADDONS = ("mace_les", "painn_les", "mace_rsa", "painn_rsa", "mace_ewald", "painn_ewald")
HEADS = tuple(f"solvation_{b}" for b in ("schnet", "painn", "nequip", "allegro", "mace", "equiformerv2"))
SEEDS = len(campaign.DEFAULT_SEEDS)


def _render(job, epochs=2, extra="--lr 0.001"):
    return campaign.render_job(job, SCRATCH, REPO, epochs, extra, None)


def _bash_ok(tmp_path, script):
    path = tmp_path / "job.sh"
    path.write_text(script)
    return subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True).returncode == 0


def test_base_model_set_is_untouched_and_addons_are_opt_in():
    assert set(launch.MODEL_SPECS) == {"schnet", "painn", "nequip", "allegro", "mace", "equiformerv2"}
    assert {j.model for j in campaign.expand_phase("phase2_train_spice")} == set(launch.MODEL_SPECS)
    assert set(campaign.PHASES).isdisjoint(addons.PHASES) and set(addons.PHASES) <= set(campaign.ALL_PHASES)


@pytest.mark.parametrize("model", ADDONS)
def test_addon_specs_use_the_image_of_their_base_and_the_glue_module(model):
    spec = launch.all_specs()[model]
    base = model.partition("_")[0]
    assert spec.image == {"mace": "mlip-mpnn", "painn": "mlip-legacy"}[base]
    assert spec.module == f"baselines.trainers.{model}" and spec.takes_model_flag is False
    assert spec.eval_module == "baselines.slurm.addon_eval"


@pytest.mark.parametrize("model", ADDONS)
def test_addon_script_trains_with_the_glue_and_evaluates_with_addon_eval(model, tmp_path):
    job = campaign.expand_phase("phase2_train_calibration", (0,), models=(model,), datasets=("rmd17",))[0]
    assert job.model == model and job.image == launch.all_specs()[model].image
    script = _render(job)
    assert f"python -m baselines.trainers.{model} --data-dir" in script and "--epochs 2 --lr 0.001" in script
    assert f"python -m baselines.slurm.addon_eval --model {model}" in script and "--out" in script and "metrics.json" in script
    assert "--model " + model not in script.split("addon_eval")[0]  # the glue entry points take no --model
    assert "#SBATCH --mem=90G" in script and "--gres=gpu:1" in script and "$TPL_" not in script
    assert f"{SCRATCH}/{job.image}.sif" in script and _bash_ok(tmp_path, script)


@pytest.mark.parametrize("model", ADDONS)
def test_addon_runs_in_every_train_phase_family_when_named(model):
    for phase, families in campaign.TRAIN_PHASE_DATASETS.items():
        jobs = campaign.expand_phase(phase, models=(model,))
        assert jobs and {j.family for j in jobs} == set(families) and {j.model for j in jobs} == {model}
        assert len({j.run_name for j in jobs}) == len(jobs)


def test_addons_join_the_pilot_and_the_exclude_filter():
    pilot = campaign.expand_phase("phase2_train_calibration", models=("mace", "mace_les"), pilot=True)
    assert len(pilot) == 6 and {j.seed for j in pilot} == {0}
    kept = campaign.expand_phase("phase2_train_ani1x", models=("mace_les", "mace_rsa"), exclude=("mace_rsa@ani1x",))
    assert {j.model for j in kept} == {"mace_les"}


def test_unknown_model_is_still_rejected():
    with pytest.raises(ValueError):
        launch.train_commands("mace_foo", "/e", "/r", 0, 1)


def test_e4_phase_expands_every_head_split_and_seed_without_export_dependency(tmp_path):
    jobs = campaign.expand_phase(addons.E4_PHASE)
    assert len(jobs) == len(HEADS) * (2 + 3 + 3) * SEEDS == 240
    assert {j.model for j in jobs} == set(HEADS) and {j.dataset for j in jobs} == {"freesolv", "solvtum", "combined"}
    assert {j.split for j in jobs if j.dataset == "freesolv"} == {"random", "scaffold"}
    assert {j.split for j in jobs if j.dataset != "freesolv"} == {"random", "solute", "solvent"}
    assert len({j.run_name for j in jobs}) == len(jobs)
    assert {j.partition for j in jobs if j.model == "solvation_equiformerv2"} == {"gpu_a100"}
    assert {j.partition for j in jobs if j.model != "solvation_equiformerv2"} == {"gpu_v100s"}
    narrowed = campaign.expand_phase(addons.E4_PHASE, models=("mace",), datasets=("freesolv",), seeds=(0,))
    assert [(j.model, j.split) for j in narrowed] == [("solvation_mace", "random"), ("solvation_mace", "scaffold")]
    assert len(campaign.expand_phase(addons.E4_PHASE, pilot=True)) == len(HEADS) * 3


@pytest.mark.parametrize("model", HEADS)
def test_solvation_script_runs_the_head_module_with_its_own_resources(model, tmp_path):
    job = campaign.expand_phase(addons.E4_PHASE, (0,), models=(model,), datasets=("solvtum",))[2]
    assert job.split == "solvent"
    script = _render(job, extra="--max-steps 500")
    assert "-m baselines.slurm.solvation_run --head-module " + addons.head_module(model) in script
    assert "--dataset solvtum --split-kind solvent" in script and "--seed 0 --max-steps 500" in script
    assert "--epochs" not in script and "split.json" not in script and "run_eval" not in script
    assert "#SBATCH --mem=32G" in script and "#SBATCH --cpus-per-task=4" in script and "--gres=gpu:1" in script
    assert f"{SCRATCH}/{launch.all_specs()[model].image}.sif" in script and "$TPL_" not in script and _bash_ok(tmp_path, script)
    assert f"{SCRATCH}/runs/{addons.E4_PHASE}/{job.run_name}" in script


def test_head_modules_exist_as_files():
    trainers = Path(__file__).resolve().parents[1] / "trainers"
    for model in HEADS:
        assert (trainers / (addons.head_module(model).rpartition(".")[2] + ".py")).is_file()


def test_campaign_cli_renders_addon_and_e4_scripts(tmp_path):
    out = tmp_path / "out"
    assert campaign.main(["--phase", "phase2_train_ani1x", "--models", "painn_ewald", "--scratch-root", SCRATCH, "--out-dir", str(out), "--seeds", "0"]) == 0
    assert len(list((out / "phase2_train_ani1x").glob("*.sbatch"))) == 1
    assert campaign.main(["--phase", addons.E4_PHASE, "--models", "mace", "--datasets", "combined", "--seeds", "0", "1", "--scratch-root", SCRATCH,
                          "--out-dir", str(out)]) == 0
    assert len(list((out / addons.E4_PHASE).glob("*.sbatch"))) == 2 * 3


def test_queue_tasks_for_addons_need_the_export_and_heads_need_none(tmp_path):
    qdir = tmp_path / "q"
    assert campaign.main(["--phase", "phase2_train_ani1x", "--models", "mace_les", "painn_rsa", "--seeds", "0", "--scratch-root", SCRATCH,
                          "--out-dir", str(tmp_path / "c1"), "--queue-dir", str(qdir)]) == 0
    assert campaign.main(["--phase", addons.E4_PHASE, "--models", "painn", "--datasets", "freesolv", "--seeds", "0", "--scratch-root", SCRATCH,
                          "--out-dir", str(tmp_path / "c2"), "--queue-dir", str(qdir)]) == 0
    q = TaskQueue(str(qdir))
    tasks = [q.load("pending", i) for i in q.ids("pending")]
    by_model = {m: [t for t in tasks if t.meta["model"] == m] for m in ("mace_les", "painn_rsa", "solvation_painn")}
    assert [len(v) for v in by_model.values()] == [1, 1, 2] and {t.resource for t in tasks} == {"gpu"}
    assert by_model["mace_les"][0].requires == f"{SCRATCH}/exports/ani1x_ani1x_group_n100000/split.json"
    assert {t.requires for t in by_model["solvation_painn"]} == {None}
    assert {t.marker for t in by_model["solvation_painn"]} == {
        f"{SCRATCH}/runs/{addons.E4_PHASE}/solvation_painn_freesolv_{kind}_s0/metrics.json" for kind in ("random", "scaffold")}


def _fake_apptainer(tmp_path, monkeypatch):
    fake = tmp_path / "bin"
    fake.mkdir()
    exe = fake / "apptainer"
    exe.write_text('#!/bin/bash\n'
                   'echo "$*" >> "$FAKE_LOG"\n'
                   'prev=""; for a in "$@"; do\n'
                   '  if [[ "$prev" == "--out" || "$prev" == "--run-dir" ]]; then target="$a"; fi\n'
                   '  prev="$a"\n'
                   'done\n'
                   'case "$*" in\n'
                   '  *baselines.slurm.addon_eval*) mkdir -p "$(dirname "$target")"; echo "{}" > "$target";;\n'
                   '  *baselines.slurm.solvation_run*) mkdir -p "$target"; echo "{}" > "$target/metrics.json";;\n'
                   'esac\n')
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "fake.log"))
    return tmp_path / "fake.log"


def test_addon_and_head_tasks_run_through_a_real_worker_with_a_fake_container(tmp_path, monkeypatch):
    scratch, qdir = tmp_path / "scratch", tmp_path / "q"
    log = _fake_apptainer(tmp_path, monkeypatch)
    export = scratch / "exports" / "ani1x_ani1x_group_n100000"
    export.mkdir(parents=True)
    (export / "split.json").write_text("{}")
    common = ["--seeds", "0", "--scratch-root", str(scratch), "--queue-dir", str(qdir)]
    assert campaign.main(["--phase", "phase2_train_ani1x", "--models", "mace_ewald", *common, "--out-dir", str(tmp_path / "c1")]) == 0
    assert campaign.main(["--phase", addons.E4_PHASE, "--models", "schnet", "--datasets", "freesolv", *common, "--out-dir", str(tmp_path / "c2")]) == 0
    q = TaskQueue(str(qdir))
    Worker(q, "gpu", ["0"], "local.t", poll_s=0.05, heartbeat_s=0.05, idle_exit_s=1.0, log=lambda m: None).run()
    assert q.counts() == {"pending": 0, "running": 0, "done": 3, "failed": 0}
    text = log.read_text()
    assert "baselines.trainers.mace_ewald" in text and "baselines.slurm.addon_eval --model mace_ewald" in text
    assert "baselines.slurm.solvation_run --head-module baselines.trainers.solvation_schnet" in text


def test_slurm_addons_doc_rows_point_at_the_defining_lines():
    import ast
    import re

    root = Path(__file__).resolve().parents[1]
    rows = re.findall(r"`(\w+)` \| `([\w/]+\.py):(\d+)`", (root / "docs" / "slurm_addons.md").read_text())
    assert len(rows) >= 19
    for name, path, line in rows:
        node = next(n for n in ast.parse((root / path).read_text()).body if isinstance(n, ast.FunctionDef) and n.name == name)
        assert node.lineno == int(line), (path, name)


@pytest.mark.parametrize("model", ("schnet_nocharge", "painn_nocharge"))
def test_nocharge_rows_run_the_base_wrapper_and_evaluator_with_charge_none(model):
    base = model.removesuffix("_nocharge")
    assert launch.all_specs()[model] == launch.MODEL_SPECS[base] and addons.backbone(model) == base
    train, evaluate = [c for c in launch.train_commands(model, "/x", "/r", 0, 2) if "python" in c and "-m" in c][:2]
    assert f"baselines.trainers.schnetpack_wrapper --model {base} --data-dir" in train and "--charge none" in train
    assert f"baselines.evaluation.run_eval --model {base} " in evaluate and model not in train.replace("--model " + base, "")
    assert "--charge none" not in " ".join(launch.train_commands(base, "/x", "/r", 0, 2))
