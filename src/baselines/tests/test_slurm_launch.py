from __future__ import annotations

import inspect
import os
import re
import subprocess
import sys
from pathlib import Path

_REPO_SRC = Path(__file__).resolve().parents[2]
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

import pytest

from baselines.slurm import launch

BASE = dict(job_name="j", partition="gpu_v100s", image="/s/mlip-mpnn.sif", run_dir="/s/runs/r", commands=["echo hi"], scratch_root="/s", repo_dir="/s/Eq-FSA")


def test_template_renders_directives_binds_and_commands():
    text = launch.render_sbatch(**BASE)
    for needle in ("#SBATCH --job-name=j", "#SBATCH --partition=gpu_v100s", "#SBATCH --gres=gpu:1", "#SBATCH --time=5-00:00:00",
                   'IMAGE="/s/mlip-mpnn.sif"', '--bind "$SCRATCH_REAL:/s"', '--bind "$REPO_REAL:/repo:ro"', "--no-home", "/opt/image_digest.txt:ro", "echo hi",
                   'export SINGULARITYENV_PYTHONPATH="/repo/src"', 'export APPTAINERENV_PYTHONPATH="/repo/src"',
                   'command -v apptainer || command -v singularity', 'exec --nv "${BINDS[@]}"', "#SBATCH --output=logs/%x_%j.out"):
        assert needle in text, needle
    assert "$TPL_" not in text and "/s/mlip-mpnn.sif.sha256" in text
    assert "/usr/bin/singularity" not in text  # hard-coded path replaced by a PATH lookup


def test_multiline_commands_appear_once_and_never_in_the_header_comment():
    text = launch.render_sbatch(**{**BASE, "commands": ["echo first_cmd", "echo second_cmd", "echo third_cmd"]})
    for cmd in ("echo first_cmd", "echo second_cmd", "echo third_cmd"):
        assert text.count(cmd) == 1, cmd
    header = text.split("set -euo pipefail")[0]
    assert "second_cmd" not in header and "first_cmd" not in header


def test_binds_use_the_canonical_scratch_path_when_scratch_is_a_symlink(tmp_path):
    # Regression (Burgundy CPU nodes): $HOME/scratch is a symlink into /gpfs1, which the container does not have there, so binding the symlink and
    # letting the automatic home mount restore it made every scratch path fail inside. The bind source must be the resolved directory, mounted
    # at the path the job commands use, and the home mount must be off.
    real = tmp_path / "real"
    (real / "Eq-FSA").mkdir(parents=True)
    (real / "mlip-mpnn.sif").write_text("")
    link = tmp_path / "home" / "scratch"
    link.parent.mkdir()
    link.symlink_to(real)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "apptainer").write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$ARGS_OUT"\n')
    (bin_dir / "srun").write_text('#!/bin/bash\nexec "$@"\n')
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    script = launch.render_sbatch(**{**BASE, "scratch_root": str(link), "repo_dir": str(link / "Eq-FSA"), "image": str(link / "mlip-mpnn.sif"),
                                     "run_dir": str(link / "runs" / "r"), "commands": ["sing true"]})
    (tmp_path / "job.sh").write_text(script)
    args_out = tmp_path / "args.txt"
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "SLURM_CPUS_PER_TASK": "1", "ARGS_OUT": str(args_out)}
    done = subprocess.run(["bash", str(tmp_path / "job.sh")], capture_output=True, text=True, cwd=tmp_path, env=env)
    assert done.returncode == 0, done.stderr
    args = args_out.read_text().splitlines()
    assert "--no-home" in args
    assert f"{real.resolve()}:{link}" in args and f"{(real / 'Eq-FSA').resolve()}:/repo:ro" in args
    assert f"{link}:{link}" not in args  # the symlink itself is never the bind source


def test_cpu_job_has_no_gres_and_no_nv_flag():
    text = "\n".join(ln for ln in launch.render_sbatch(**{**BASE, "gpus": 0}).splitlines() if not ln.lstrip().startswith("#") or ln.startswith("#SBATCH"))
    assert "--gres" not in text and "--nv" not in text


def test_default_walltime_by_partition():
    for partition, expected in (("gpu_v100s", "5-00:00:00"), ("gpu_a100", "5-00:00:00"), ("gpu_a40-test", "02:00:00"), ("stingy", "05:00:00")):
        assert f"--time={expected}" in launch.render_sbatch(**{**BASE, "partition": partition})
    assert "--time=00:15:00" in launch.render_sbatch(**BASE, smoke=True)
    assert "--time=1-00:00:00" in launch.render_sbatch(**BASE, time="1-00:00:00")


def test_unknown_partition_without_explicit_time_raises():
    with pytest.raises(ValueError, match="--time is required"):
        launch.render_sbatch(**{**BASE, "partition": "mystery"})
    assert "--time=01:00:00" in launch.render_sbatch(**{**BASE, "partition": "mystery"}, time="01:00:00")


def test_unknown_model_and_force_field_and_image_rejected():
    with pytest.raises(ValueError, match="unknown model"):
        launch.train_commands("equiformer", "/e", "/r", 0, 1)  # Equiformer v1 was dropped
    with pytest.raises(ValueError, match="forcefield must be"):
        launch.classical_commands("amber99", "/e", "/r", "/c")
    with pytest.raises(ValueError, match="no smoke test"):
        launch.smoke_commands("mlip-foundation")  # tier 3 was dropped


def test_train_commands_pass_seed_epochs_extra_args_and_quote_paths():
    cmds = launch.train_commands("mace", "/e x", "/r", 4, 9, "--lr 0.001")
    train = next(c for c in cmds if "--run-dir" in c and "run_eval" not in c)
    evaluate = cmds[-1]
    assert "train_time.jsonl" in train and "--data-dir '/e x'" in train and "--seed 4" in train and "--epochs 9" in train and "--lr 0.001 ||" in train
    assert evaluate.startswith("[[ -f /r/metrics.json ]] || ") and "--seed 4" in evaluate


def test_export_commands_skip_a_complete_export():
    lines = launch.export_commands("qm9", "s", "/d", "/o", None, None, None, 0)
    assert lines[0].startswith("if [[ -f /o/split.json ]]") and "already complete" in lines[0] and lines[-1] == "fi"


def test_main_writes_a_script_and_never_submits(tmp_path, capsys):
    out = tmp_path / "x.sbatch"
    code = launch.main(["--model", "equiformerv2", "--export-dir", "/s/exports/e", "--run-dir", "/s/runs/r", "--scratch-root", "/s",
                        "--repo-dir", "/s/Eq-FSA", "--partition", "gpu_a100", "--out", str(out)])
    assert code == 0 and out.exists()
    assert "baselines.trainers.fairchem_wrapper" in out.read_text() and f"sbatch {out}" in capsys.readouterr().out


def test_launch_never_calls_sbatch_subprocess():
    call_pattern = re.compile(r"subprocess\.(run|call|Popen|check_call|check_output)\s*\(\s*\[\s*[\"']sbatch[\"']")
    code_only = "\n".join(ln for ln in inspect.getsource(launch).splitlines() if not ln.strip().startswith("#"))
    assert call_pattern.search(code_only) is None and "import subprocess" not in code_only


def _run_train_script(tmp_path, train_exit):
    import subprocess

    from baselines.slurm.launch import train_commands

    export, run = tmp_path / "export", tmp_path / "run"
    export.mkdir()
    (export / "split.json").write_text("{}")
    lines = ["set -e", f"sing() {{ sleep 0.1; return {train_exit}; }}"] + train_commands("mace", str(export), str(run), 0, 1)
    # the evaluation step is not under test: make `sing` succeed for it and create metrics.json
    script = "\n".join(lines[:2] + [l.replace("sing python -m baselines.evaluation.run_eval", "touch " + str(run / "metrics.json") + " #") for l in lines[2:]])
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True), run


def test_train_script_records_wall_time_on_success_and_on_failure(tmp_path):
    import json

    ok, run = _run_train_script(tmp_path / "a", 0) if (tmp_path / "a").mkdir() is None else None
    assert ok.returncode == 0, ok.stderr
    (rec,) = [json.loads(l) for l in (run / "train_time.jsonl").read_text().splitlines()]
    assert rec["ok"] is True and rec["seconds"] >= 0 and (run / "metrics.json").exists()
    (tmp_path / "b").mkdir()
    bad, run_b = _run_train_script(tmp_path / "b", 3)
    assert bad.returncode == 1 and not (run_b / "metrics.json").exists()      # a failed training never reaches the evaluation
    assert json.loads((run_b / "train_time.jsonl").read_text())["ok"] is False
