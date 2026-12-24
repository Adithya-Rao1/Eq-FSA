# check_outputs rules for the add-on and E4 run directories: final model files and the provenance block of metrics.json.
from __future__ import annotations

import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import pytest

from baselines.slurm import campaign, check_outputs, output_rules, addons
from baselines.slurm.campaign import job_layout

METRICS = {"val": {"energy_mae_meV": 1.0}, "test": {"energy_mae_meV": 2.0, "force_mae_meV_per_A": 3.0}}
PROVENANCE = {"git_sha": "abc", "git_dirty": False, "image_digest": "sha256:x", "data_checksum": "d", "config": {}}


def _write(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _job(model):
    if addons.is_solvation(model):
        return campaign.expand_phase(addons.E4_PHASE, (0,), models=(model,), datasets=("freesolv",))[0]
    return campaign.expand_phase("phase2_train_calibration", (0,), models=(model,), datasets=("rmd17",))[0]


def _populate(model, scratch, with_provenance=True, with_final=True):
    job = _job(model)
    _, run_dir, _ = job_layout(job, scratch)
    run = Path(run_dir)
    _write(run / "metrics.json", json.dumps({**METRICS, **({"provenance": PROVENANCE} if with_provenance else {})}))
    if with_final:
        for name in output_rules.final_files(model):
            _write(run / name)
    return job, run


def test_final_file_names_of_every_new_model():
    assert output_rules.final_files("mace_les") == ["mace_les.model"]
    assert output_rules.final_files("mace_rsa") == ["mace_rsa.model"] and output_rules.final_files("mace_ewald") == ["mace_ewald.model"]
    for model in ("painn_les", "painn_rsa", "painn_ewald"):
        assert output_rules.final_files(model) == ["TRAIN_DONE", "spk/best_model"]
    assert output_rules.final_files("solvation_mace") == ["solvation_ckpt.pt"]
    assert output_rules.final_files("mace") == []


def test_names_agree_with_the_trainer_modules():
    from baselines.trainers import mace_wrapper as mw, schnetpack_wrapper as sw
    from baselines.trainers.solvation_head import CKPT_NAME

    assert output_rules.TRAIN_DONE == sw.TRAIN_DONE and output_rules.SOLVATION_CKPT == CKPT_NAME
    assert output_rules.SPK_BEST_MODEL == sw.best_model_path("")
    for model in ("mace_les", "mace_rsa", "mace_ewald"):
        assert output_rules.final_files(model) == [mw.final_model_path("", model)]


@pytest.mark.parametrize("model", [*sorted(addons.ADDON_SPECS), *sorted(addons.SOLVATION_SPECS)])
def test_complete_run_passes_and_each_missing_piece_is_named(model, tmp_path):
    scratch = str(tmp_path)
    job, run = _populate(model, scratch)
    assert check_outputs.check_job(job, scratch) == []
    for name in output_rules.final_files(model):
        (run / name).unlink()
        assert check_outputs.check_job(job, scratch) == [f"missing {name}"]
        _write(run / name)
    _write(run / "metrics.json", json.dumps(METRICS))
    assert check_outputs.check_job(job, scratch) == ["metrics.json has no provenance block"]
    _write(run / "metrics.json", json.dumps({**METRICS, "provenance": {"git_sha": "abc"}}))
    assert check_outputs.check_job(job, scratch) == ["provenance lacks image_digest", "provenance lacks data_checksum", "provenance lacks config"]
    (run / "metrics.json").unlink()
    assert check_outputs.check_job(job, scratch) == ["missing metrics.json"]


def test_base_models_are_not_held_to_the_new_rules(tmp_path):
    job, run = _populate("schnet", str(tmp_path), with_provenance=False)
    assert check_outputs.check_job(job, str(tmp_path)) == []


def test_non_finite_test_block_is_still_reported_for_addons(tmp_path):
    job, run = _populate("mace_les", str(tmp_path))
    _write(run / "metrics.json", json.dumps({"val": {"energy_mae_meV": 1.0}, "test": {"energy_mae_meV": float("nan")}, "provenance": PROVENANCE}))
    assert check_outputs.check_job(job, str(tmp_path)) == ["test block has no finite number"]


def test_cli_checks_the_e4_phase_and_the_addon_models(tmp_path, capsys):
    scratch = str(tmp_path)
    for model in ("painn_les", "solvation_nequip"):
        _populate(model, scratch)
    args = ["--scratch-root", scratch, "--seeds", "0", "--log-dir", str(tmp_path / "nologs")]
    assert check_outputs.main(["--phase", addons.E4_PHASE, "--models", "nequip", "--datasets", "freesolv", *args]) == 1
    out = capsys.readouterr().out
    assert "OK   phase4_e4_heads/solvation_nequip_freesolv_random_s0" in out and "FAIL phase4_e4_heads/solvation_nequip_freesolv_scaffold_s0" in out
    assert check_outputs.main(["--phase", "phase2_train_calibration", "--models", "painn_les", "--datasets", "rmd17", "--only", "rmd17:aspirin", *args]) == 0
    assert "1/1 jobs complete" in capsys.readouterr().out
