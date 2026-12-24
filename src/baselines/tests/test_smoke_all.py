# smoke_all: every registry id has a case, the rendered commands name real phases, models and data sets, missing data gives BLOCKED, the table counts.
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.experiments import registry
from baselines.slurm import campaign, check_outputs, e2_phases, smoke_all, addons
from baselines.slurm.launch import all_specs


def ctx(root="/s"):
    return argparse.Namespace(scratch_root=root, repo_dir=f"{root}/Eq-FSA")


def test_every_registry_id_has_a_case():
    assert {c.exp for c in smoke_all.build_cases()} == set(registry.EXPERIMENTS)


def test_case_ids_are_unique():
    ids = [smoke_all.case_id(c) for c in smoke_all.build_cases()]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("case", smoke_all.build_cases(), ids=smoke_all.case_id)
def test_commands_use_known_phases_models_and_datasets(case):
    choices = {*campaign.DATASET_FAMILIES, *addons.E4_SPLITS, *e2_phases.dataset_keys()}
    for st in case.stages:
        assert st.phase in campaign.ALL_PHASES
        for flag in ("--models", "--datasets"):
            if flag in st.args:
                tail = st.args[st.args.index(flag) + 1:]
                values = tail[:next((i for i, a in enumerate(tail) if a.startswith("--")), len(tail))]
                assert values and all((v in all_specs()) if flag == "--models" else (v in choices) for v in values)
    cmds = smoke_all.commands(case, ctx())
    assert len(cmds) == 3 * len(case.stages)
    assert all(argv[0] == "python3" for _, argv in cmds)


def test_cases_render_the_registry_tasks(tmp_path):
    for case in smoke_all.build_cases():
        for st in case.stages:
            jobs = campaign.expand_phase(st.phase, (0,), "SPICE.hdf5", campaign.ANI1X_FILENAME, None, None, False, campaign.PARTITION["cpu"], None,
                                         campaign.parse_caps(None), (), "short", None, (), "--allow-deferred" in st.render)
            assert jobs or st.phase == "phase5_e5"


def test_list_mode_prints_every_id(capsys):
    assert smoke_all.main(["--list", "--scratch-root", "/s"]) == 0
    out = capsys.readouterr().out
    for exp in registry.EXPERIMENTS:
        if exp != "E5":
            assert f"## {exp}." in out
    assert "--phase phase5_e2k_sweep" in out and "--allow-deferred" in out and "--resource cpu" in out and "--resource gpu" in out


def test_blocked_when_data_is_missing(tmp_path):
    case = next(c for c in smoke_all.build_cases() if c.exp == "E1" and c.dataset == "ani1x")
    status, secs, why = smoke_all.run_case(case, ctx(str(tmp_path)))
    assert (status, secs) == ("BLOCKED", 0.0) and "ani1x" in why


def test_e5_has_no_tasks_and_passes(tmp_path):
    case = next(c for c in smoke_all.build_cases() if c.exp == "E5")
    assert smoke_all.run_case(case, ctx(str(tmp_path)))[0] == "PASS"
    assert registry.expand("E5") == []


def test_table_and_counts():
    rows = [{"exp": "E2c", "model": "schnet", "dataset": "random_charges", "status": "PASS", "seconds": 12.4, "values": "force_mae=1"},
            {"exp": "E1", "model": "schnet", "dataset": "md22", "status": "BLOCKED", "seconds": 0, "values": "-"},
            {"exp": "E4", "model": "solvation_mace", "dataset": "freesolv", "status": "FAIL", "seconds": 3, "values": "-"}]
    text = smoke_all.render_table(rows)
    assert "| E2c | schnet | random_charges | PASS | 12 | force_mae=1 |" in text
    assert text.rstrip().endswith("PASS: 1, FAIL: 1, BLOCKED: 1")


def test_key_values_reads_test_block_and_protocol(tmp_path):
    (tmp_path / "metrics.json").write_text(json.dumps({"test": {"n_structures": 5, "force_mae_meV_per_A": 3.5, "energy_mae_meV": 1.25}}))
    (tmp_path / "protocol_x.json").write_text(json.dumps({"metrics": {"tail_mae": 7.0}}))
    assert smoke_all.key_values(str(tmp_path)) == "force_mae_meV_per_A=3.5 tail_mae=7"
    assert smoke_all.key_values(str(tmp_path / "none")) == "-"


def test_check_outputs_accepts_allow_deferred(tmp_path, capsys):
    argv = ["--phase", "phase5_e3", "--scratch-root", str(tmp_path), "--only", "schnet", "--allow-deferred", "--log-dir"]
    assert check_outputs.main(argv) == 1
    assert "phase5_e3/E3__schnet" in capsys.readouterr().out


def test_report_step_runs_the_three_report_commands():
    cmds = smoke_all.report_commands(ctx())
    assert [c[3] for c in cmds] == ["e2-tables", "e4-tables", "figures"]
    assert all(c[c.index("--results-root") + 1] == "/s/runs" for c in cmds)


def test_run_values_strips_the_phase_prefix_of_done_files(tmp_path):
    case = next(c for c in smoke_all.build_cases() if c.exp == "E4" and c.model == "solvation_schnet" and c.dataset == "freesolv")
    root = str(tmp_path)
    done = tmp_path / "smoke" / "queue" / smoke_all.case_id(case) / "phase4_e4_heads" / "done"
    done.mkdir(parents=True)
    (done / "phase4_e4_heads__solvation_schnet_freesolv_random_s0.json").write_text("{}")
    run = tmp_path / "runs" / "phase4_e4_heads" / "solvation_schnet_freesolv_random_s0"
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps({"test": {"mae_kcal_per_mol": 0.5, "mae_meV": 21.7}}))
    assert "1 runs with results" in smoke_all.run_values(case, ctx(root)) and "mae_kcal_per_mol=0.5" in smoke_all.run_values(case, ctx(root))


def test_run_values_keeps_registry_task_ids_without_phase_prefix(tmp_path):
    case = next(c for c in smoke_all.build_cases() if c.exp == "E2g")
    done = tmp_path / "smoke" / "queue" / smoke_all.case_id(case) / "phase5_e2g" / "done"
    done.mkdir(parents=True)
    (done / "E2g__schnet_dipeptides_s0.json").write_text("{}")
    run = tmp_path / "runs" / "phase5_e2g" / "E2g__schnet_dipeptides_s0"
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps({"test": {"force_mae_meV_per_A": 9.0}}))
    assert "force_mae_meV_per_A=9" in smoke_all.run_values(case, ctx(str(tmp_path)))
