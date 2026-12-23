"""config/hparam_sweeps.yaml: schema, registry names, wrapper flags and defaults, trial arithmetic, doc traceability, tuning integration."""
from __future__ import annotations

import copy
import importlib
import json
import re
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pytest

pytest.importorskip("yaml")

from baselines.slurm import estimate, sweeps, tuning
from baselines.slurm.launch import all_specs

DOC = Path(__file__).resolve().parents[1] / "docs" / "hyperparameters.md"
SWEEP = sweeps.load_sweep()
MODELS = sorted(SWEEP["models"])


def _parser(model: str):
    if model.startswith("solvation_"):
        from baselines.trainers import solvation_head

        return solvation_head.base_parser("test")
    return importlib.import_module(all_specs()[model].module).build_parser()


def test_the_shipped_file_validates():
    sweeps.validate(copy.deepcopy(SWEEP))
    assert SWEEP["scope"]["seeds"] == [0] and len(MODELS) == 21


def test_every_model_is_in_the_registry():
    assert not set(MODELS) - set(all_specs())


@pytest.mark.parametrize("model", MODELS)
def test_every_flag_exists_in_the_wrapper_and_the_axis_default_is_its_default(model):
    try:
        parser = _parser(model)
    except ImportError as e:
        pytest.skip(f"{model}: wrapper not importable here ({e})")
    actions = {o: a for a in parser._actions for o in a.option_strings}
    for axis in SWEEP["models"][model]["axes"]:
        assert axis["flag"] in actions, f"{model}: {axis['flag']} is not a flag of its wrapper"
        default = actions[axis["flag"]].default
        if default is not None:
            assert axis["default"] == pytest.approx(default) if isinstance(default, float) else axis["default"] == default, (model, axis["flag"])


def test_family_defaults_agree_with_the_builtin_grid_defaults():
    for model in ("schnet", "painn", "nequip", "mace", "equiformerv2", "mace_les", "painn_les", "lode"):
        for axis in SWEEP["models"][model]["axes"]:
            if axis["flag"] == "--lr":
                assert axis["default"] == pytest.approx(tuning.DEFAULT_LR[model]), model


def test_groups_cover_the_representative_instances_of_the_tuning_phase():
    for family, instance in tuning.REPRESENTATIVE.items():
        assert SWEEP["groups"][family]["representative"] == instance


@pytest.mark.parametrize("edit,message", [
    (lambda s: s["models"]["mace"]["axes"][0].update(low=1.0, high=0.5), "low"),
    (lambda s: s["models"]["mace"]["axes"][0].update(default=5.0), "default"),
    (lambda s: s["models"]["mace"]["axes"][1].update(sources=["no-such-paper"]), "unknown source"),
    (lambda s: s["models"]["mace"]["axes"][1].update(flag="lr"), "--"),
    (lambda s: s["models"]["mace"]["axes"][1].update(values=[5, 5], default=5), "distinct"),
    (lambda s: s["models"]["mace"]["axes"][1].update(dist="gamma"), "dist"),
    (lambda s: s["models"]["mace"].update(trials=0), "trials"),
    (lambda s: s["models"]["mace"].update(families=["nowhere"]), "unknown family"),
    (lambda s: s["groups"]["qm9"].update(epochs=0), "positive"),
    (lambda s: s["groups"]["qm9"].update(metric="test_mae"), "metric"),
    (lambda s: s["sources"]["mace-2022"].update(status="memory"), "status"),
    (lambda s: s["models"]["mace"]["axes"][1].update(status="verified", sources=[]), "needs sources"),
    (lambda s: s["models"]["mace"]["anchors"][0]["flags"].update({"--no-such": 1}), "anchor"),
])
def test_invalid_files_are_rejected(edit, message):
    bad = copy.deepcopy(SWEEP)
    edit(bad)
    with pytest.raises(ValueError, match=message):
        sweeps.validate(bad)


def test_a_verified_axis_cannot_cite_an_unread_source():
    bad = copy.deepcopy(SWEEP)
    bad["sources"]["mace-2022"]["status"] = "unverified"
    with pytest.raises(ValueError, match="was not read"):
        sweeps.validate(bad)


@pytest.mark.parametrize("model", MODELS)
def test_trial_lists_have_the_stated_size_and_stay_inside_the_axes(model):
    for family in SWEEP["models"][model]["families"]:
        listed = sweeps.trials(SWEEP, model, family)
        assert len(listed) == sweeps.n_trials(SWEEP, model, family) == SWEEP["models"][model]["trials"]
        assert [t for t, _ in listed] == [f"sw{i:03d}" for i in range(len(listed))]
        assert len({json.dumps(p, sort_keys=True) for _, p in listed}) == len(listed)
        axes = {a["flag"]: a for a in sweeps.axes_for(SWEEP, model, family)}
        assert listed[0][1] == {f: a["default"] for f, a in axes.items()}
        for _, point in listed:
            assert set(point) == set(axes)
            for flag, value in point.items():
                a = axes[flag]
                assert value in a["values"] if a["dist"] == "categorical" else a["low"] * 0.999 <= value <= a["high"] * 1.001
        assert sweeps.trials(SWEEP, model, family) == listed


def test_anchors_come_right_after_the_defaults_and_only_for_their_families():
    mace = sweeps.trials(SWEEP, "mace", "rmd17")
    assert mace[1][1]["--forces-weight"] == 1000.0 and mace[1][1]["--num-channels"] == 256 and mace[1][1]["--lr"] == 0.01
    assert not any(p["--num-channels"] == 256 and p["--batch-size"] == 5 and p["--forces-weight"] == 1000.0 for _, p in sweeps.trials(SWEEP, "mace", "spice")[:2])
    assert sweeps.trials(SWEEP, "allegro", "rmd17")[1][1]["--r-max"] == 7.0


def test_the_grid_search_expands_the_product_with_the_default_first():
    small = copy.deepcopy(SWEEP)
    small["models"]["lode"].update(search="grid", axes=[a for a in small["models"]["lode"]["axes"] if a["dist"] == "categorical"][:2])
    listed = sweeps.trials(small, "lode", "rmd17")
    assert len(listed) == sweeps.n_trials(small, "lode", "rmd17") == 9
    assert listed[0][1] == {a["flag"]: a["default"] for a in small["models"]["lode"]["axes"]}


def test_different_seeds_or_models_draw_differently():
    other = copy.deepcopy(SWEEP)
    other["seed"] = 1
    assert sweeps.trials(other, "mace", "spice") != sweeps.trials(SWEEP, "mace", "spice")
    assert sweeps.trials(SWEEP, "nequip", "spice") != sweeps.trials(SWEEP, "allegro", "spice")


def test_budget_arithmetic_uses_the_measured_minutes_and_lists_the_rest():
    b = sweeps.budget(SWEEP, ["mace"], ["qm9", "rmd17"])
    assert b["rows"][0] == ("mace", "qm9", 16, 8, 36.0, pytest.approx(16 * 8 * 36.0 / 60))
    assert b["gpu_hours"] == pytest.approx(16 * 8 * 36.0 / 60) and b["unknown"] == ["mace on rmd17 (16 trials)"]
    assert ("mace", "rmd17") not in estimate.EPOCH_MINUTES
    assert sweeps.budget(SWEEP, ["lode"], ["rmd17"])["unknown"] == ["lode on rmd17 (12 trials)"]
    total = sweeps.budget(SWEEP)
    assert total["gpu_hours"] == pytest.approx(sum(r[5] for r in total["rows"] if r[5] is not None))


def test_the_doc_status_column_is_traceable_to_the_sources_list():
    sources = SWEEP["sources"]
    seen_verified = 0
    for line in DOC.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not line.startswith("|") or len(cells) < 4 or cells[-1] not in ("verified", "unverified"):
            continue
        ids = re.findall(r"`([a-z0-9-]+)`", cells[-2])
        assert all(i in sources for i in ids), f"unknown source id in: {line}"
        if cells[-1] == "verified":
            seen_verified += 1
            assert ids and all(sources[i]["status"] == "read" for i in ids), f"verified row without a read source: {line}"
    assert seen_verified > 40
    cited = set(re.findall(r"`([a-z]+[a-z0-9]*-[a-z0-9-]+)`", DOC.read_text())) & set(sources)
    assert cited == set(sources), f"sources never cited in the doc: {sorted(set(sources) - cited)}"


def test_the_doc_function_rows_have_the_right_lines():
    import ast

    tree = ast.parse((Path(sweeps.__file__)).read_text())
    lines = {n.name: n.lineno for n in tree.body if isinstance(n, ast.FunctionDef)}
    for line in DOC.read_text().splitlines():
        m = re.match(r"\| `(\w+)` \| `slurm/sweeps\.py:(\d+)`", line)
        if m:
            assert lines[m[1]] == int(m[2]), f"{m[1]} is at line {lines[m[1]]}"


def test_tuning_grid_without_a_sweep_is_unchanged_and_with_one_returns_its_trials():
    assert tuning.grid("mace", "rmd17", "short") == tuning.grid("mace", "rmd17", "short", None)
    assert tuning.grid("mace", "rmd17", "short", SWEEP) == sweeps.trials(SWEEP, "mace", "rmd17")
    assert tuning.grid("mace", "rmd17", "none", SWEEP) == [] and tuning.grid("mace", "dimers", "short", SWEEP) == []


def test_select_reads_sweep_runs_and_writes_the_winning_flags(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "tuned"
    listed = dict(sweeps.trials(SWEEP, "mace", "rmd17"))
    for tag, val in (("sw000", 50.0), ("sw001", 30.0), ("sw002", 40.0)):
        d = runs / "phase1b_tune" / f"mace_rmd17-aspirin_rmd17_split_0_val50_tune-{tag}_s0"
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({"val": {"force_mae_meV_per_A": val, "energy_mae_meV": 1.0}}))
    written = tuning.select(str(runs), "short", str(out), production_epochs=500, log=lambda m: None, sweep=SWEEP)
    assert written["mace_rmd17.json"]["args"] == listed["sw001"] and written["mace_rmd17.json"]["epochs"] == 500


def test_render_cli_prints_trials_and_budget(capsys):
    assert tuning.main(["--sweep-file", "--render", "--models", "mace", "--families", "qm9"]) == 0
    out = capsys.readouterr().out
    assert "mace on qm9" in out and "sw015" in out and "76.8" in out and "GPU-hours" in out
    assert tuning.main(["--sweep-file", "--render", "--models", "lode", "--families", "rmd17", "--no-trials"]) == 0
    out = capsys.readouterr().out
    assert "NOT INCLUDED" in out and "sw000" not in out


def test_cli_requires_the_arguments_of_the_selection_mode():
    with pytest.raises(SystemExit):
        tuning.main([])
    with pytest.raises(SystemExit):
        tuning.main(["--render"])
