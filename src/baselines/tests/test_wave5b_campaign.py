# E2 and E2k campaign phases: counts against the registry, queue tasks and dependencies, filters, image digest binding, smoke images, estimate and tuning skips.
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.experiments import registry
from baselines.experiments.protocols import schema
from baselines.slurm import campaign, check_outputs, e2_phases, estimate, only_filter, run_local, tuning
from baselines.slurm.taskqueue import Task, TaskQueue

S = "/s"
READY = [i for i, spec in registry.EXPERIMENTS.items() if not spec.deferred and i.startswith("E2")]
E1_MODELS = (*registry.BASELINES, *registry.ADDONS)


def _queue(tmp_path, phase, *extra, scratch=S):
    out, q = tmp_path / "out", tmp_path / "q"
    assert campaign.main(["--phase", phase, "--scratch-root", scratch, "--out-dir", str(out), "--queue-dir", str(q), *extra]) == 0
    return out, TaskQueue(str(q))


def _all(q):
    return [q.load(s, i) for s in ("pending", "done") for i in q.ids(s)]


@pytest.mark.parametrize("exp_id", READY)
def test_rendered_queue_task_count_equals_the_registry_dry_run_count(tmp_path, exp_id):
    expected = len(registry.expand(exp_id))
    _, q = _queue(tmp_path, f"phase5_{exp_id.lower()}")
    tasks = _all(q)
    assert len(tasks) == expected == len(campaign.expand_phase(f"phase5_{exp_id.lower()}"))
    assert {t.id for t in tasks} == {t.task_id for t in registry.expand(exp_id)}


def test_e1_and_e4_phases_also_match_the_registry_counts():
    e1 = sum(len(campaign.expand_phase(p, models=E1_MODELS)) for p in ("phase2_train_calibration", "phase2_train_spice", "phase2_train_ani1x"))
    assert e1 == len(registry.expand("E1")) == 1200
    assert len(campaign.expand_phase("phase4_e4_heads")) == len(registry.expand("E4")) == 240


def test_train_tasks_wait_for_their_export_and_finish_on_the_protocol_file(tmp_path):
    _, q = _queue(tmp_path, "phase5_e2a", "--models", "mace", "--seeds", "0", "--datasets", "dimer_CC")
    (t,) = _all(q)
    assert t.requires == f"{S}/exports/dimer_CC_fixed_train_test/split.json" and t.resource == "gpu" and t.phase == "phase5_e2a"
    assert t.marker == f"{S}/runs/phase5_e2a/{t.id}/protocol_binding_curve.json"
    text = Path(t.script).read_text()
    assert text.index("baselines.trainers.mace_wrapper") < text.index("baselines.evaluation.run_eval") < text.index("protocols.cli binding_curve")
    _, q2 = _queue(tmp_path / "c", "phase5_e2c", "--models", "mace", "--seeds", "0")
    assert _all(q2)[0].marker.endswith("/metrics.json")  # standard protocol: no protocol step


def test_protocol_step_per_experiment_matches_the_registry(tmp_path):
    for exp_id in ("E2a", "E2b", "E2g"):
        jobs = campaign.expand_phase(f"phase5_{exp_id.lower()}", seeds=(0,))
        assert {j.protocol for j in jobs} == {registry.EXPERIMENTS[exp_id].protocol}
    for exp_id in ("E2c", "E2d", "E2e", "E2f", "E2k"):
        assert {j.protocol for j in campaign.expand_phase(f"phase5_{exp_id.lower()}", seeds=(0,))} == {""}


def test_flags_learning_curve_fraction_cutoff_and_charge_embed(tmp_path):
    f = campaign.expand_phase("phase5_e2f", models=("mace", "schnet"), seeds=(1,), datasets=("water",))
    assert sorted({j.extra.split("--train-fraction ")[1] for j in f if j.model == "mace"}) == sorted(str(x) for x in registry.LEARNING_CURVE_FRACTIONS)
    sch = next(j for j in f if j.model == "schnet")
    assert "--charge embed" in " ".join(campaign.job_commands(sch, S, 1, ""))
    k = campaign.expand_phase("phase5_e2k", models=("mace", "schnet"), seeds=(0,), datasets=("random_charges",))
    assert {j.extra for j in k if j.model == "mace"} == {f"--r-max {c}" for c in registry.CUTOFFS}
    assert {j.extra.split()[-1] for j in k if j.model == "schnet" and "--cutoff" in j.extra} == {str(c) for c in registry.CUTOFFS}


def test_no_charge_rows_only_on_charge_varying_sets():
    b = campaign.expand_phase("phase5_e2b", seeds=(0,))
    assert {j.model for j in b} >= {"schnet_nocharge", "painn_nocharge"}
    assert "--charge none" in " ".join(campaign.job_commands(next(j for j in b if j.model == "painn_nocharge"), S, 1, ""))
    assert not any(j.model.endswith("_nocharge") for j in campaign.expand_phase("phase5_e2d"))


def test_priority_order_exports_then_e2_then_e4_then_e1(tmp_path):
    exports = campaign.expand_phase("phase5_e2_export")
    e2 = campaign.expand_phase("phase5_e2a", seeds=(0, 4))
    groups = campaign.expand_phase("phase5_e2k_sweep")
    e4 = campaign.expand_phase("phase4_e4_heads")
    e1 = campaign.expand_phase("phase2_train_calibration", datasets=("rmd17",), models=("mace",))
    pr = campaign.task_priority
    assert max(map(pr, exports)) == 0 < min(map(pr, e2))
    assert max(map(pr, e2 + groups)) < min(map(pr, e4)) < max(map(pr, e4)) < min(map(pr, e1))
    assert [pr(j) for j in e2 if j.seed == 0][0] < [pr(j) for j in e2 if j.seed == 4][0]


def test_exports_are_one_cpu_task_per_distinct_registry_dataset(tmp_path):
    _, q = _queue(tmp_path, "phase5_e2_export")
    tasks = _all(q)
    names = {d.name for i in e2_phases.ORDER for d in registry.EXPERIMENTS[i].datasets}
    assert len(tasks) == len(names) == 16 and {t.resource for t in tasks} == {"cpu"}
    t = next(t for t in tasks if "water_random" in t.id)
    assert t.marker == f"{S}/exports/water_random_80_10_10/split.json" and "baselines.export.longrange_cli water_random_80_10_10" in Path(t.script).read_text()


def test_group_tasks_wait_for_every_member_run(tmp_path):
    _, q = _queue(tmp_path, "phase5_e2f_curve", "--models", "mace", "--seeds", "0", "1", scratch=str(tmp_path / "scratch"))
    tasks = _all(q)
    assert len(tasks) == 2 and all(len(t.requires_all) == 16 and t.resource == "cpu" for t in tasks)
    t = tasks[0]
    for p in t.requires_all[:-1]:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        Path(p).write_text("{}")
    assert q.claim("cpu", "w") is None  # one member still missing
    Path(t.requires_all[-1]).parent.mkdir(parents=True, exist_ok=True)
    Path(t.requires_all[-1]).write_text("{}")
    assert q.claim("cpu", "w").id == t.id
    assert "protocols.cli learning_curve --run-dir" in Path(t.script).read_text()


def test_cutoff_sweep_groups_are_one_per_dataset(tmp_path):
    jobs = campaign.expand_phase("phase5_e2k_sweep")
    assert len(jobs) == 4 and {j.protocol for j in jobs} == {"cutoff_sweep"}
    assert all(len(json.loads(j.group_json)) == 6 * 4 * 5 for j in jobs)


def test_deferred_ids_are_expressible_only_with_the_flag(tmp_path, capsys):
    assert campaign.main(["--phase", "phase5_e3", "--scratch-root", S, "--out-dir", str(tmp_path)]) == 2
    assert "deferred" in capsys.readouterr().err
    assert len(campaign.expand_phase("phase5_e3", allow_deferred=True)) == len(registry.expand("E3")) == 480
    assert campaign.main(["--phase", "phase5_e5", "--scratch-root", S, "--out-dir", str(tmp_path), "--allow-deferred"]) == 1  # no tasks
    assert max(campaign.task_priority(j) for j in campaign.expand_phase("phase2_train_spice", models=("mace",))) < min(
        campaign.task_priority(j) for j in campaign.expand_phase("phase5_e3", allow_deferred=True))


def test_datasets_accepts_e2_keys_and_rejects_unknown(tmp_path):
    assert {j.dataset for j in campaign.expand_phase("phase5_e2e", datasets=("ko_c10", "ko_ag3"))} == {"ko_c10", "ko_ag3"}
    with pytest.raises(SystemExit):
        campaign.main(["--phase", "phase5_e2e", "--scratch-root", S, "--out-dir", str(tmp_path), "--datasets", "nonsense"])
    assert campaign.main(["--phase", "phase5_e2c", "--scratch-root", S, "--out-dir", str(tmp_path), "--datasets", "random_charges", "--models", "mace", "--seeds", "0"]) == 0


def test_only_filters_by_model_dataset_and_experiment():
    assert only_filter.classify(["E2c", "mace", "rmd17:aspirin"]) == ({"E2c"}, {"mace"}, {"rmd17:aspirin"})
    jobs = campaign.expand_phase("phase5_e2e", only=("mace", "ko_c10"))
    assert jobs and {(j.model, j.dataset) for j in jobs} == {("mace", "ko_c10")}
    assert campaign.expand_phase("phase5_e2e", only=("E2a",)) == []
    e1 = campaign.expand_phase("phase2_train_calibration", models=("mace", "schnet"), datasets=("rmd17",), only=("mace", "rmd17:aspirin"))
    assert {(j.model, j.dataset) for j in e1} == {("mace", "rmd17:aspirin")}
    assert len(campaign.expand_phase("phase0_smoke", only=("mace",))) == 4  # smoke tests are kept
    assert {j.model for j in campaign.expand_phase("phase4_e4_heads", only=("E4", "solvation_mace"))} == {"solvation_mace"}
    assert campaign.expand_phase("phase4_e4_heads", only=("E1",)) == []


def test_pilot_runs_seed_zero_only():
    assert {j.seed for j in campaign.expand_phase("phase5_e2c", pilot=True)} == {0}


def _fake_apptainer(tmp_path):
    log = tmp_path / "calls.log"
    fake = tmp_path / "bin" / "apptainer"
    fake.parent.mkdir()
    fake.write_text(f'#!/bin/bash\necho "$@" >> {log}\nfor a in "$@"; do if [[ "$a" == *:/opt/image_digest.txt:ro ]]; then cat "${{a%%:*}}" >> {log}.digest; fi; done\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    return log


def _run_export_task(tmp_path, scratch, sidecar):
    job = campaign.expand_phase("phase5_e2_export", datasets=("water",))[0]
    image = scratch / f"{job.image}.sif"
    image.parent.mkdir(parents=True, exist_ok=True)
    image.write_text("")
    if sidecar:
        Path(f"{image}.sha256").write_text(sidecar + "\n")
    script = tmp_path / "task.sh"
    script.write_text(run_local.local_script(job, str(scratch), str(tmp_path / "repo"), 1, "", "apptainer", 2, resolve_container=True))
    log = _fake_apptainer(tmp_path)
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    done = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env, cwd=tmp_path)
    return done, log


def test_queue_script_binds_the_digest_sidecar_to_the_path_run_eval_reads(tmp_path):
    done, log = _run_export_task(tmp_path, tmp_path / "scratch", "abc123def")
    assert done.returncode == 0, done.stderr
    assert "WARNING" not in done.stderr and f"{tmp_path / 'scratch'}/mlip-mpnn.sif.sha256:/opt/image_digest.txt:ro" in log.read_text()
    assert Path(f"{log}.digest").read_text().strip() == "abc123def"


def test_missing_sidecar_gives_an_empty_digest_and_a_warning_not_an_invented_value(tmp_path):
    done, log = _run_export_task(tmp_path, tmp_path / "scratch", None)
    assert done.returncode == 0, done.stderr
    assert "no digest sidecar" in done.stderr and "provenance.image_digest will be empty" in done.stderr
    assert "/opt/image_digest.txt:ro" in log.read_text() and Path(f"{log}.digest").read_text() == ""


def test_sbatch_template_has_the_same_digest_behavior(tmp_path):
    text = campaign.render_job(campaign.expand_phase("phase2_train_ani1x", models=("mace",), seeds=(0,))[0], S, "/r", 1, "", None)
    assert '--bind "$DIGEST_SIDECAR:/opt/image_digest.txt:ro"' in text and "no digest sidecar" in text and ".no_image_digest" in text


def test_smoke_defaults_stay_four_and_all_images_adds_lode_and_lorem(tmp_path):
    assert [j.image for j in campaign.expand_phase("phase0_smoke")] == list(campaign.SMOKE_IMAGES)
    assert [j.image for j in campaign.expand_phase("phase0_smoke", all_images=True)][-2:] == ["mlip-lode", "mlip-lorem"]
    out, q = _queue(tmp_path, "phase0_smoke", "--all-images")
    scripts = sorted(p.name for p in (out / "phase0_smoke").glob("*.sbatch"))
    assert "smoke_mlip-lode.sbatch" in scripts and "smoke_mlip-lorem.sbatch" in scripts and len(scripts) == 6
    assert (out / "submit_phase0_smoke.sh").is_file() and not _all(q)
    assert "import featomic.torch" in (out / "phase0_smoke" / "smoke_mlip-lode.sbatch").read_text()


def test_estimate_covers_e2_and_e4_and_lists_what_is_missing():
    fams = estimate.experiment_families()
    assert fams["e2f"][0] == 2 * 8 and fams["e4"][0] == 8 and "lode" in fams["e2c"][1] and "lode" not in fams["e2k"][1]
    result = estimate.estimate({"e2c": 10, "e4": 10}, 5, 8, {("mace", "e2c"): 2.0}, ("mace", "schnet", "solvation_mace"))
    assert [r[:3] for r in result["rows"]] == [("mace", "e2c", 5)] and result["inapplicable"] == {"e4": ["mace", "schnet"], "e2c": ["solvation_mace"]}
    text = estimate.render(result, 8)
    assert "NOT INCLUDED" in text and "schnet on e2c" in text and "--timing MODEL:FAMILY=MIN" in text and "SKIPPED on e4" in text


def test_tuning_names_what_it_skips_instead_of_failing(tmp_path, capsys):
    assert tuning.skip_messages(("mace", "solvation_mace", "schnet_nocharge"), ("rmd17", "sn2", "freesolv")) and not tuning.skip_messages(("mace",), ("qm9",))
    code = campaign.main(["--phase", "phase1b_tune", "--scratch-root", S, "--out-dir", str(tmp_path), "--models", "mace", "--datasets", "rmd17", "sn2"])
    out = capsys.readouterr().out
    assert code == 0 and "skipped: no tuning grid for data sets sn2" in out
    assert campaign.main(["--phase", "phase1b_tune", "--scratch-root", S, "--out-dir", str(tmp_path), "--datasets", "sn2"]) == 1


def test_check_outputs_requires_a_valid_protocol_file(tmp_path):
    job = campaign.expand_phase("phase5_e2g", seeds=(0,), models=("mace",))[0]
    _, run_dir, _ = campaign.job_layout(job, str(tmp_path))
    os.makedirs(run_dir)
    Path(run_dir, "metrics.json").write_text(json.dumps({"val": {"energy_mae_meV": 1.0}, "test": {"energy_mae_meV": 1.0}}))
    assert check_outputs.check_job(job, str(tmp_path)) == ["missing protocol_dipeptide.json"]
    Path(run_dir, "protocol_dipeptide.json").write_text("{not json")
    assert "invalid" in check_outputs.check_job(job, str(tmp_path))[0]
    schema.write_result(schema.make_result("dipeptide", "mace", 0, ["dipeptides_glu_arg_test"], "test", {"force_mae_meV_per_A": 1.0}), run_dir)
    assert check_outputs.check_job(job, str(tmp_path)) == []
    assert run_local.done_marker(job, str(tmp_path)) == f"{run_dir}/protocol_dipeptide.json"


def test_queue_tasks_json_round_trip_with_requires_all():
    t = Task("a", "a", "p", "cpu", "s", "l", requires_all=["/x", "/y"])
    assert Task.from_json(t.to_json()).requires_all == ["/x", "/y"]
    assert Task.from_json('{"id": "a", "run_name": "a", "phase": "p", "resource": "cpu", "script": "s", "log": "l"}').requires_all == []


def test_sbatch_mode_renders_scripts_for_e2_jobs_and_groups(tmp_path):
    assert campaign.main(["--phase", "phase5_e2g", "--scratch-root", S, "--out-dir", str(tmp_path), "--models", "mace", "--seeds", "0", "--epochs", "3"]) == 0
    (script,) = (tmp_path / "phase5_e2g").glob("*.sbatch")
    text = script.read_text()
    assert "--epochs 3" in text and "protocols.cli dipeptide" in text and "--gres=gpu:1" in text and f"{S}/exports/dipeptides_glu_arg_test" in text
    assert campaign.main(["--phase", "phase5_e2k_sweep", "--scratch-root", S, "--out-dir", str(tmp_path), "--models", "mace", "--seeds", "0"]) == 0
    group = next((tmp_path / "phase5_e2k_sweep").glob("*random_charges*.sbatch")).read_text()
    assert "--gres" not in group and "member run unfinished" in group and "protocols.cli cutoff_sweep --run-dir" in group
