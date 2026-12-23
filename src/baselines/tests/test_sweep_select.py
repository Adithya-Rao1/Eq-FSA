"""Selection from finished sweep trials: literature default unless beaten by more than min_improvement; audit table; files for every instance."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import copy

import pytest

pytest.importorskip("yaml")

from baselines.slurm import campaign, hparams, sweep_select, sweeps, tuning

SWEEP = sweeps.load_sweep()
KEY = {"mace": "rmd17", "schnet": "dimer_CC", "painn": "random_charges", "solvation_mace": "freesolv"}


def _run(root, model, key, tag, val, metric="force_mae_meV_per_A", seed=0):
    job = next(j for j in campaign.expand_phase("phase1b_tune", sweep=SWEEP, models=(model,), datasets=(key,)) if j.tag == tag)
    d = Path(root) / "phase1b_tune" / job.run_name.replace("_s0", f"_s{seed}")
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"val": {metric: val}}))


def _select(tmp_path, sweep=SWEEP, **kw):
    out = tmp_path / "out"
    rows = sweep_select.select(sweep, str(tmp_path / "runs"), str(out), log=lambda m: None, **kw)
    return rows, out


def test_a_clear_winner_replaces_the_literature_default_and_is_audited(tmp_path):
    for tag, v in (("sw000", 50.0), ("sw001", 45.0), ("sw002", 40.0)):
        _run(tmp_path / "runs", "mace", "rmd17", tag, v)
    rows, out = _select(tmp_path)
    (row,) = rows
    assert row["decision"] == "switched to sw002" and row["improvement"] == pytest.approx(0.2) and row["finished"] == 3 and row["total"] == 8
    assert row["literature"]["value"] == 50.0 and row["wrapper_default"]["value"] == 45.0 and row["best"]["flags"] == dict(sweeps.trials(SWEEP, "mace", "rmd17"))["sw002"]
    assert json.loads((out / "mace_rmd17.json").read_text())["args"] == row["best"]["flags"]
    report = json.loads((out / "sweep_report.json").read_text())
    assert report[0]["chosen"] == "sw002" and "switched to sw002" in (out / "sweep_report.md").read_text() and "+20.0%" in (out / "sweep_report.md").read_text()


def test_a_small_gain_or_a_tie_keeps_the_literature_default(tmp_path):
    for tag, v in (("sw000", 100.0), ("sw001", 98.0), ("sw002", 100.0)):  # exactly 2% is not more than 2%
        _run(tmp_path / "runs", "mace", "rmd17", tag, v)
    rows, out = _select(tmp_path)
    assert rows[0]["decision"] == "kept literature default" and rows[0]["chosen"] == "sw000"
    assert json.loads((out / "mace_rmd17.json").read_text())["args"] == dict(sweeps.trials(SWEEP, "mace", "rmd17"))["sw000"]


def test_a_gain_just_above_the_threshold_switches_and_measured_noise_raises_the_bar(tmp_path):
    for tag, v in (("sw000", 100.0), ("sw001", 97.0)):
        _run(tmp_path / "runs", "mace", "rmd17", tag, v)
    assert _select(tmp_path)[0][0]["decision"] == "switched to sw001"
    noisy = copy.deepcopy(SWEEP)
    noisy["selection"]["seed_noise_relative"] = 0.05
    rows, _ = _select(tmp_path, noisy)
    assert rows[0]["decision"] == "kept literature default" and rows[0]["threshold"] == 0.05


def test_no_file_without_the_literature_trial_and_with_require_complete(tmp_path):
    _run(tmp_path / "runs", "mace", "rmd17", "sw002", 10.0)
    rows, out = _select(tmp_path)
    assert rows[0]["decision"].startswith("pending") and not (out / "mace_rmd17.json").exists()
    _run(tmp_path / "runs", "mace", "rmd17", "sw000", 20.0)
    rows, out = _select(tmp_path, require_complete=True)
    assert not (out / "mace_rmd17.json").exists() and rows[0]["finished"] == 2
    assert (_select(tmp_path)[1] / "mace_rmd17.json").exists()


def test_only_seed_zero_validation_runs_count(tmp_path):
    _run(tmp_path / "runs", "mace", "rmd17", "sw000", 20.0)
    _run(tmp_path / "runs", "mace", "rmd17", "sw001", 1.0, seed=1)
    _run(tmp_path / "runs", "mace", "rmd17", "sw002", None)
    assert _select(tmp_path)[0][0]["finished"] == 1


def test_every_instance_of_a_group_gets_the_file_and_no_charge_rows_share_the_decision(tmp_path):
    for tag, v in (("sw000", 10.0), ("sw001", 9.0)):
        _run(tmp_path / "runs", "schnet", "dimer_CC", tag, v)
    _, out = _select(tmp_path)
    names = sorted(p.name for p in out.glob("schnet*_dimer_*.json"))
    assert names == sorted(f"{m}_{i}.json" for m in ("schnet", "schnet_nocharge") for i in SWEEP["groups"]["dimers"]["instances"])
    assert len({(out / n).read_text() for n in names}) == 1
    assert hparams.load_hparams("schnet_nocharge", "dimer_AA", [str(out)])["args"] == hparams.load_hparams("schnet", "dimer_CC", [str(out)])["args"]
    assert not list(out.glob("*nocharge*qm9*"))


def test_e1_groups_have_no_aliases_and_addons_inherit_the_base_decision_where_untuned(tmp_path):
    for tag, v in (("sw000", 10.0), ("sw001", 8.0)):
        _run(tmp_path / "runs", "mace", "rmd17", tag, v)
    _, out = _select(tmp_path)
    assert sorted(p.name for p in out.glob("*.json") if p.name.startswith(("mace", "painn"))) == ["mace_rmd17.json"]
    runs = tmp_path / "runs2"
    for tag, v in (("sw000", 10.0), ("sw001", 8.0)):
        _run(runs, "mace", "qm9", tag, v, metric="energy_mae_meV")
    out2 = tmp_path / "out2"
    sweep_select.select(SWEEP, str(runs), str(out2), log=lambda m: None)
    assert (out2 / "mace_les_qm9.json").exists() and json.loads((out2 / "mace_les_qm9.json").read_text())["args"] == json.loads((out2 / "mace_qm9.json").read_text())["args"]
    assert not (out2 / "painn_les_qm9.json").exists()


def test_metrics_per_group_and_boolean_flags_round_trip_through_hparams(tmp_path):
    _run(tmp_path / "runs", "solvation_mace", "freesolv", "sw000", 2.0, metric="rmse_kcal_per_mol")
    _run(tmp_path / "runs", "solvation_mace", "freesolv", "sw001", 1.0, metric="rmse_kcal_per_mol")
    _run(tmp_path / "runs", "mace", "qm9", "sw000", 7.0, metric="energy_mae_meV")
    rows, out = _select(tmp_path)
    assert {(r["model"], r["group"], r["metric"]) for r in rows} == {("solvation_mace", "freesolv", "val_rmse"), ("mace", "qm9", "val_energy_mae")}
    assert hparams.load_hparams("solvation_mace", "freesolv", [str(out)])["args"] == dict(sweeps.trials(SWEEP, "solvation_mace", "freesolv"))["sw001"]
    les = tmp_path / "les"
    _run(les, "mace_les", "water", "sw000", 3.0)
    sweep_select.select(SWEEP, str(les), str(tmp_path / "o3"), log=lambda m: None)
    assert "--les-remove-self" in hparams.args_to_cli(hparams.load_hparams("mace_les", "water", [str(tmp_path / "o3")])["args"]).split()


def test_cli_writes_files_and_prints_the_table(tmp_path, capsys):
    for tag, v in (("sw000", 50.0), ("sw002", 40.0)):
        _run(tmp_path / "runs", "mace", "rmd17", tag, v)
    assert tuning.main(["--sweep-file", "--runs-root", str(tmp_path / "runs"), "--out-dir", str(tmp_path / "o"), "--production-epochs", "300"]) == 0
    out = capsys.readouterr().out
    assert "| model | group |" in out and "switched to sw002" in out
    assert json.loads((tmp_path / "o" / "mace_rmd17.json").read_text())["epochs"] == 300
    assert split_ok("mace_rmd17-aspirin_rmd17_split_0_val50_tune-sw003_s0") == ("mace", "rmd17", "sw003", 0)


def split_ok(name):
    return sweep_select.split_run_name(SWEEP, name)
