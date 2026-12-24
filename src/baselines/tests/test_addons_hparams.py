# Tuning grids of the add-on models (LES, RSA, Ewald-MP) and their estimate entries; grid flags are checked against the real glue parsers where the library is installed.
from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

from baselines.slurm import addon_grids, campaign, estimate, hparams, tuning

ADDONS = addon_grids.ADDON_MODELS
SHORT_POINTS = {"les": 4, "rsa": 4, "ewald": 6}


def test_addon_model_names_match_the_campaign_registry():
    from baselines.slurm import addons

    assert set(ADDONS) == set(addons.ADDON_SPECS) and len(ADDONS) == 6


@pytest.mark.parametrize("model", ADDONS)
def test_grid_sizes_start_at_the_default_and_tags_are_unique_and_selectable(model):
    kind = model.partition("_")[2]
    short, full = tuning.grid(model, "rmd17", "short"), tuning.grid(model, "rmd17", "full")
    assert len(short) == 3 + SHORT_POINTS[kind] and len(full) == 8 + SHORT_POINTS[kind] + 2
    assert tuning.grid(model, "rmd17", "none") == []
    assert short[0][1] == {"--lr": pytest.approx(tuning.DEFAULT_LR[model])}
    for grid in (short, full):
        tags = [t for t, _ in grid]
        assert len(set(tags)) == len(tags) and all("_" not in t.replace("_e", "", 1) for t in tags)
    assert len(tuning.grid(model, "qm9", "full")) == 4 + SHORT_POINTS[kind] + 2  # energy-only: no energy-weight axis


def test_addon_grid_leaves_the_six_base_grids_unchanged():
    for model in ("schnet", "painn", "nequip", "allegro", "mace", "equiformerv2"):
        assert len(tuning.grid(model, "rmd17", "short")) == 3 and len(tuning.grid(model, "rmd17", "full")) == 8


def test_addons_train_with_the_lr_and_energy_weight_of_their_base():
    assert tuning.DEFAULT_LR["mace_rsa"] == tuning.DEFAULT_LR["mace"] and tuning.DEFAULT_LR["painn_les"] == tuning.DEFAULT_LR["painn"]
    assert tuning.ENERGY_FLAG["painn_ewald"] == tuning.ENERGY_FLAG["painn"] and tuning.ENERGY_FLAG["mace_les"] == tuning.ENERGY_FLAG["mace"]


def test_addon_axes_and_batch_sizes_use_the_documented_values():
    assert dict(addon_grids.points("mace_les", "short"))["sigma0p5"] == {"--les-sigma": 0.5}
    assert dict(addon_grids.points("painn_rsa", "short"))["hid64"] == {"--rsa-hidden": 64}
    assert dict(addon_grids.points("mace_ewald", "short"))["nshells64"] == {"--ewald-n-shells": 64}
    assert dict(addon_grids.points("mace_ewald", "full"))["bs64"] == {"--batch-size": 64}
    assert dict(addon_grids.points("painn_les", "full"))["bs5"] == {"--batch-size": 5}
    assert addon_grids.points("mace", "short") == []


def test_tune_phase_schedules_the_addon_grid_and_renders_its_flags():
    jobs = campaign.expand_phase("phase1b_tune", models=("mace_les",), datasets=("rmd17",), tune_scope="short")
    assert len(jobs) == 7 and {j.dataset for j in jobs} == {"rmd17:aspirin"} and all(j.tune_epochs == 3 for j in jobs)
    job = next(j for j in jobs if j.tag == "dl4")
    assert job.tune_args == "--les-dl 4.0" and job.run_name == "mace_les_rmd17-aspirin_rmd17_split_0_val50_tune-dl4_s0"
    script = campaign.render_job(job, "/s", "/s/Eq-FSA", *campaign.job_hparams(job, None, None, ""), None)
    assert "--les-dl 4.0" in script and "--epochs 3" in script
    assert not [j for j in campaign.expand_phase("phase1b_tune", datasets=("rmd17",)) if "_" in j.model]


def test_select_maps_addon_run_names_back_to_flags_and_writes_loadable_hparams(tmp_path):
    jobs = campaign.expand_phase("phase1b_tune", models=("mace_les",), datasets=("rmd17",), tune_scope="short")
    for i, job in enumerate(jobs):
        run = tmp_path / "runs" / "phase1b_tune" / job.run_name
        run.mkdir(parents=True)
        error = 1.0 if job.tag == "sigma0p5" else 10.0 + i
        (run / "metrics.json").write_text(json.dumps({"val": {"force_mae_meV_per_A": error}, "test": {}}))
    out = tmp_path / "tuned"
    written = tuning.select(str(tmp_path / "runs"), "short", str(out), production_epochs=200, log=lambda m: None)
    assert set(written) == {"mace_les_rmd17.json"}
    loaded = hparams.load_hparams("mace_les", "rmd17", [str(out)])
    assert loaded["epochs"] == 200 and loaded["args"] == {"--les-sigma": 0.5}
    assert hparams.args_to_cli(loaded["args"]) == "--les-sigma 0.5"


def test_grid_defaults_equal_the_config_dataclasses():
    pytest.importorskip("torch")
    from baselines.longrange.addons.ewald_mp import EwaldMPConfig
    from baselines.longrange.addons.les import LesConfig
    from baselines.longrange.addons.rsa import RSAConfig

    configs = {"les": LesConfig(), "rsa": RSAConfig(), "ewald": EwaldMPConfig()}
    fields = {"--les-sigma": "sigma", "--les-dl": "dl", "--rsa-k-cutoff": "k_cutoff", "--rsa-hidden": "hidden", "--ewald-n-rbf": "n_rbf",
              "--ewald-k-cutoff": "k_cutoff", "--ewald-n-shells": "n_shells"}
    for kind, axes in addon_grids.ADDON_AXES.items():
        for _, flag, default, _ in axes:
            assert getattr(configs[kind], fields[flag]) == default, flag


@pytest.mark.parametrize("model", ADDONS)
def test_every_grid_flag_is_accepted_by_the_glue_parser(model):
    module = pytest.importorskip(f"baselines.trainers.{model}")
    parser = module.build_parser()
    model_flag = ["--model", "painn"] if model == "painn_rsa" else []  # reuses the SchNetPack parser, whose --model is required
    for scope in ("short", "full"):
        for _, args in tuning.grid(model, "rmd17", scope):
            argv = [*model_flag, "--data-dir", "/d", "--run-dir", "/r", *shlex.split(hparams.args_to_cli(args)), "--epochs", "3"]
            parser.parse_args(argv)
    parser.parse_args([*model_flag, "--data-dir", "/d", "--run-dir", "/r", "--seed", "1", "--epochs", "2", "--energy-weight", "0.5"])


def test_estimate_lists_addon_timings_as_placeholders():
    timings = estimate.placeholder_timings(estimate.EPOCH_MINUTES)
    assert timings[("mace_les", "qm9")] == pytest.approx(36.0 * 1.3) and timings[("painn_rsa", "spice")] == pytest.approx(2.3 * 1.6)
    assert ("mace_ewald", "md22") in timings and ("painn_les", "md22") not in timings and ("schnet_les", "qm9") not in timings
    result = estimate.estimate({"qm9": 10}, 1, 1, timings, models=("mace_les", "mace"))
    text = estimate.render(result, 1)
    assert "mace_les*" in text and "placeholder timings" in text
    assert [r[0] for r in result["rows"]] == ["mace_les"] and result["unknown"] == ["mace on qm9 (1 runs)"]


def test_estimate_cli_prefers_measured_numbers_over_placeholders(capsys):
    assert estimate.main(["--epochs", "qm9=1", "--seeds", "1", "--gpus", "1", "--models", "mace", "mace_rsa", "--timing", "mace_rsa:qm9=50"]) == 0
    out = capsys.readouterr().out
    assert "50.0" in out and "36.0" in out and "mace_rsa*" in out
