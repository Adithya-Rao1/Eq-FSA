# Caps, --exclude, default seeds and hparams files of slurm/campaign.py and slurm/hparams.py; rendering only, nothing is submitted or trained.
from __future__ import annotations

import json
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.slurm import campaign, hparams
from baselines.slurm.campaign import CAPS, NO_CAPS, cap_suffix, parse_caps

SCRATCH = "/s"


def _export_for(dataset: str):
    return next(j for j in campaign.expand_phase("phase1_export", datasets=(dataset.split(":")[0],)) if j.dataset == dataset)



def test_ani1x_keeps_its_original_export_name_so_existing_exports_are_found():
    assert _export_for("ani1x").export_name == "ani1x_ani1x_group_n100000"


def test_uncapped_families_keep_their_original_names():
    assert _export_for("qm9").export_name == "qm9_gilmer_110k_10k_rest"
    assert _export_for("rmd17:aspirin").export_name == "rmd17-aspirin_rmd17_split_0_val50"


def test_capped_md22_and_spice_get_distinct_export_names():
    assert _export_for("md22:DHA").export_name == "md22-DHA_md22_fixed_v5000_t20000"
    assert _export_for("spice").export_name == "spice_molecule_95_5_val5_n200000_v5000_t20000"


def test_export_command_passes_the_caps_and_only_the_set_ones():
    md22 = campaign.job_commands(_export_for("md22:DHA"), SCRATCH, 1, "")
    text = "\n".join(md22)
    assert "--max-val 5000" in text and "--max-test 20000" in text and "--max-train" not in text
    spice = "\n".join(campaign.job_commands(_export_for("spice"), SCRATCH, 1, ""))
    assert "--max-train 200000" in spice


def test_train_and_classical_jobs_point_at_the_same_capped_export_as_the_export_job():
    exports = {j.export_name for j in campaign.expand_phase("phase1_export")}
    for phase in ("phase2_train_calibration", "phase2_train_spice", "phase2_train_ani1x", "phase3_classical"):
        for job in campaign.expand_phase(phase):
            assert job.export_name in exports, (phase, job.export_name)


def test_parse_caps_overrides_and_none_keeps_a_split_whole():
    caps = parse_caps(["md22=none,none,none", "spice=1000,100,200"])
    assert caps["md22"] == NO_CAPS and caps["spice"] == (1000, 100, 200)
    assert caps["ani1x"] == CAPS["ani1x"]
    assert cap_suffix("md22", caps["md22"]) == ""


@pytest.mark.parametrize("spec", ["md22", "md22=1,2", "nosuch=1,2,3", "md22=a,b,c"])
def test_parse_caps_rejects_malformed_specs(spec):
    with pytest.raises(ValueError):
        parse_caps([spec])


def test_a_cap_override_changes_the_export_name_consistently():
    caps = parse_caps(["md22=none,100,200"])
    names = {j.export_name for j in campaign.expand_phase("phase1_export", datasets=("md22",), caps=caps)}
    trained = {j.export_name for j in campaign.expand_phase("phase2_train_calibration", datasets=("md22",), caps=caps)}
    assert trained <= names and all(n.endswith("_v100_t200") for n in names)



def test_exclude_drops_a_dataset_from_every_phase_but_keeps_smoke_tests():
    for phase in ("phase1_export", "phase2_train_calibration", "phase3_classical"):
        jobs = campaign.expand_phase(phase, datasets=("md22",), exclude=("md22:buckyball-catcher",))
        assert jobs and not any(j.dataset == "md22:buckyball-catcher" for j in jobs)
    assert len(campaign.expand_phase("phase0_smoke", exclude=("smoke",))) == 6


def test_exclude_can_target_one_model_only():
    jobs = campaign.expand_phase("phase3_classical", datasets=("md22",), exclude=("gaff2@md22:buckyball-catcher",))
    left = [(j.model, j.dataset) for j in jobs if j.dataset == "md22:buckyball-catcher"]
    assert left == [("openff", "md22:buckyball-catcher")]


def test_default_seed_count_is_five_and_pilot_still_uses_one():
    assert campaign.DEFAULT_SEEDS == (0, 1, 2, 3, 4)
    full = campaign.expand_phase("phase2_train_ani1x")
    assert len(full) == 6 * 5
    assert len(campaign.expand_phase("phase2_train_ani1x", pilot=True)) == 6



def _write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data))


def test_no_files_means_wrapper_defaults_and_one_epoch(tmp_path):
    assert hparams.resolve("mace", "qm9", [str(tmp_path)], None, "") == (1, "")


def test_model_file_then_family_file_override_key_by_key(tmp_path):
    _write(tmp_path / "mace.json", {"epochs": 100, "args": {"--lr": 0.01, "--batch-size": 32}})
    _write(tmp_path / "mace_md22.json", {"epochs": 300, "args": {"--lr": 0.002}})
    assert hparams.load_hparams("mace", "qm9", [str(tmp_path)]) == {"epochs": 100, "args": {"--lr": 0.01, "--batch-size": 32}}
    assert hparams.load_hparams("mace", "md22", [str(tmp_path)]) == {"epochs": 300, "args": {"--lr": 0.002, "--batch-size": 32}}


def test_a_later_directory_overrides_an_earlier_one(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    _write(a / "schnet.json", {"epochs": 50, "args": {"--lr": 0.001}})
    _write(b / "schnet_rmd17.json", {"args": {"--lr": 0.0005}})  # tuned result: no epochs given, so the default file's 50 stays
    assert hparams.load_hparams("schnet", "rmd17", [str(a), str(b)]) == {"epochs": 50, "args": {"--lr": 0.0005}}


def test_cli_epochs_beat_the_file_and_cli_extra_args_come_last(tmp_path):
    _write(tmp_path / "painn.json", {"epochs": 100, "args": {"--lr": 0.001}})
    assert hparams.resolve("painn", "qm9", [str(tmp_path)], 7, "--lr 0.5") == (7, "--lr 0.001 --lr 0.5")


def test_boolean_flags_and_dropped_values():
    assert hparams.args_to_cli({"--a": True, "--b": False, "--c": None, "--d": "x y"}) == "--a --d 'x y'"


@pytest.mark.parametrize("bad", [{"epoch": 3}, {"args": {"lr": 1}}, {"args": {"--epochs": 3}}, [1, 2]])
def test_malformed_hparam_files_are_rejected(tmp_path, bad):
    _write(tmp_path / "mace.json", bad)
    with pytest.raises(ValueError):
        hparams.load_hparams("mace", "qm9", [str(tmp_path)])


def test_the_rendered_training_script_uses_the_hparams_for_its_own_family(tmp_path):
    _write(tmp_path / "mace_qm9.json", {"epochs": 40, "args": {"--lr": 0.003}})
    qm9_job = next(j for j in campaign.expand_phase("phase2_train_calibration", models=("mace",), datasets=("qm9",)) if j.seed == 0)
    md22_job = next(j for j in campaign.expand_phase("phase2_train_calibration", models=("mace",), datasets=("md22",)) if j.seed == 0)
    e, extra = campaign.job_hparams(qm9_job, [str(tmp_path)], None, "")
    assert "--epochs 40" in "\n".join(campaign.job_commands(qm9_job, SCRATCH, e, extra)) and "--lr 0.003" in extra
    e, extra = campaign.job_hparams(md22_job, [str(tmp_path)], None, "")
    assert (e, extra) == (1, "")


def test_cli_end_to_end_applies_caps_exclude_seeds_and_hparams(tmp_path):
    hp = tmp_path / "hp"
    hp.mkdir()
    _write(hp / "schnet.json", {"epochs": 9, "args": {"--lr": 0.002}})
    out = tmp_path / "camp"
    code = campaign.main(["--phase", "phase2_train_calibration", "--scratch-root", SCRATCH, "--out-dir", str(out), "--models", "schnet",
                          "--datasets", "md22", "--exclude", "md22:buckyball-catcher", "--seeds", "0", "1", "--hparams-dir", str(hp),
                          "--cap", "md22=none,100,200"])
    assert code == 0
    scripts = sorted((out / "phase2_train_calibration").glob("*.sbatch"))
    assert len(scripts) == 6 * 2
    assert not any("buckyball" in p.name for p in scripts)
    text = scripts[0].read_text()
    assert "--epochs 9" in text and "--lr 0.002" in text and "_v100_t200" in text
