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
def test_every_flag_exists_in_the_wrapper_and_the_wrapper_default_is_its_default(model):
    try:
        parser = _parser(model)
    except ImportError as e:
        pytest.skip(f"{model}: wrapper not importable here ({e})")
    actions = {o: a for a in parser._actions for o in a.option_strings}
    for axis in SWEEP["models"][model]["axes"]:
        assert axis["flag"] in actions, f"{model}: {axis['flag']} is not a flag of its wrapper"
        default = actions[axis["flag"]].default
        if default is not None:
            assert axis["wrapper_default"] == pytest.approx(default) if isinstance(default, float) else axis["wrapper_default"] == default, (model, axis["flag"])


def test_wrapper_defaults_agree_with_the_builtin_grid_defaults():
    for model in ("schnet", "painn", "nequip", "mace", "equiformerv2", "mace_les", "painn_les", "lode"):
        for axis in SWEEP["models"][model]["axes"]:
            if axis["flag"] == "--lr":
                assert axis["wrapper_default"] == pytest.approx(tuning.DEFAULT_LR[model]), model


def test_groups_cover_the_representative_instances_of_the_tuning_phase():
    for family, instance in tuning.REPRESENTATIVE.items():
        assert SWEEP["groups"][family]["representative"] == instance


@pytest.mark.parametrize("edit,message", [
    (lambda s: s["models"]["mace"]["axes"][0].update(default=None, lit_families=[]), "status"),
    (lambda s: s["models"]["mace"]["axes"][0].pop("default"), "literature default"),
    (lambda s: s["models"]["mace"]["axes"][0].pop("wrapper_default"), "wrapper_default missing"),
    (lambda s: s["models"]["mace"]["axes"][1].update(sources=["no-such-paper"]), "unknown source"),
    (lambda s: s["models"]["mace"]["axes"][1].update(flag="lr"), "--"),
    (lambda s: s["models"]["mace"]["axes"][1].update(factors=[0.5, -2]), "factors"),
    (lambda s: s["models"]["mace"]["axes"][1].update(status="maybe"), "status"),
    (lambda s: s["models"]["mace"].update(max_trials=0), "max_trials"),
    (lambda s: s["models"]["mace"].update(families=["nowhere"]), "families"),
    (lambda s: s["models"]["mace"].update(trial_caps={"qm9": 0}), "trial cap"),
    (lambda s: s["groups"]["qm9"].update(epochs=0), "positive"),
    (lambda s: s["groups"]["qm9"].update(metric="test_mae"), "metric"),
    (lambda s: s["groups"]["rmd17"].update(instances=["qm9"]), "also belongs"),
    (lambda s: s["selection"].update(min_improvement=1.5), "min_improvement"),
    (lambda s: s["selection"].update(tie="best"), "tie"),
    (lambda s: s["sources"]["mace-2022"].update(status="memory"), "status"),
    (lambda s: s["models"]["mace_les"].update(inherit_from="nowhere"), "inherit_from"),
    (lambda s: s["models"]["schnet"].update(combined=[{"--no-such": 2.0}]), "combined"),
])
def test_invalid_files_are_rejected(edit, message):
    bad = copy.deepcopy(SWEEP)
    edit(bad)
    with pytest.raises(ValueError, match=message):
        sweeps.validate(bad)


def test_a_literature_default_cannot_cite_an_unread_source():
    bad = copy.deepcopy(SWEEP)
    bad["sources"]["mace-2022"]["status"] = "unverified"
    with pytest.raises(ValueError, match="was not read"):
        sweeps.validate(bad)


@pytest.mark.parametrize("model", MODELS)
def test_trial_lists_are_literature_first_capped_distinct_and_deterministic(model):
    m = SWEEP["models"][model]
    for family in m["families"]:
        listed = sweeps.trials_labeled(SWEEP, model, family)
        assert 1 <= len(listed) == sweeps.n_trials(SWEEP, model, family) <= sweeps.cap(SWEEP, model, family) <= 8
        assert [t for t, _, _ in listed] == [f"sw{i:03d}" for i in range(len(listed))]
        assert len({json.dumps(p, sort_keys=True) for _, p, _ in listed}) == len(listed)
        axes = {a["flag"]: a for a in sweeps.axes_for(SWEEP, model, family)}
        assert listed[0][1] == {f: sweeps.effective(a, family)[0] for f, a in axes.items()} and listed[0][2] == "literature"
        wrapper = {f: a["wrapper_default"] for f, a in axes.items()}
        assert (wrapper in [p for _, p, _ in listed]) and (wrapper == listed[0][1] or listed[1][2] == "wrapper_default")
        assert all(set(p) == set(axes) for _, p, _ in listed)
        assert sweeps.trials_labeled(SWEEP, model, family) == listed


def test_literature_values_and_their_basis():
    mace = dict(sweeps.trials(SWEEP, "mace", "rmd17"))
    assert mace["sw000"] == {"--lr": 0.01, "--forces-weight": 1000.0, "--batch-size": 5, "--r-max": 5.0, "--num-channels": 256, "--max-l": 3}
    assert mace["sw001"]["--batch-size"] == 32 and mace["sw001"]["--forces-weight"] == 100.0
    assert sweeps.trials(SWEEP, "allegro", "rmd17")[0][1]["--r-max"] == 7.0 and sweeps.trials(SWEEP, "allegro", "qm9")[0][1]["--lr"] == 0.001
    schnet = sweeps.trials_labeled(SWEEP, "schnet", "dimers")
    assert schnet[0][1] == {a["flag"]: a["wrapper_default"] for a in sweeps.axes_for(SWEEP, "schnet", "dimers")} and schnet[1][2].startswith("--lr")
    axis = SWEEP["models"]["mace"]["axes"][1]
    assert sweeps.effective(axis, "rmd17") == (1000.0, "literature") and sweeps.effective(axis, "spice") == (25.0, "literature") and sweeps.effective(axis, "md22") == (100.0, "wrapper_default")


def test_neighbors_scale_the_trial_zero_value_and_keep_integers():
    assert sweeps.neighbors({"factors": [0.5, 2.0]}, 0.01) == [0.005, 0.02] and sweeps.neighbors({"factors": [0.5, 2.0]}, 5) == [2, 10]
    assert sweeps.neighbors({"alternatives": [False]}, True) == [False] and sweeps.neighbors({"alternatives": [True]}, False) == [True]
    assert sweeps.neighbors({"factors": [1.0, 2.0]}, 4) == [8]
    assert sweeps.neighbors({}, 4) == []


def test_whole_axes_only_and_the_cap_is_honored():
    small = copy.deepcopy(SWEEP)
    small["models"]["schnet"]["trial_caps"] = {"rmd17": 4}
    capped, full = sweeps.trials_labeled(small, "schnet", "rmd17"), sweeps.trials_labeled(SWEEP, "schnet", "rmd17")
    assert [p for _, p, _ in capped][:3] == [p for _, p, _ in full][:3] and len(capped) == 4 and capped[3][2].startswith("combined")


def test_combined_step_is_the_last_trial_where_it_fits():
    last = sweeps.trials_labeled(SWEEP, "schnet", "dimers")[-1]
    base = sweeps.trials(SWEEP, "schnet", "dimers")[0][1]
    assert last[2] == "combined --lr x2.0 --batch-size x2.0" and last[1]["--lr"] == 2 * base["--lr"] and last[1]["--batch-size"] == 2 * base["--batch-size"]


def test_budget_arithmetic_uses_the_measured_minutes_lists_the_rest_and_compares_with_the_first_proposal():
    b = sweeps.budget(SWEEP, ["mace"], ["qm9", "rmd17"])
    assert b["rows"][0] == ("mace", "qm9", 5, 8, 36.0, pytest.approx(5 * 8 * 36.0 / 60))
    assert b["gpu_hours"] == pytest.approx(5 * 8 * 36.0 / 60) and b["unknown"] == ["mace on rmd17 (8 trials)"]
    assert b["old_hours"] == pytest.approx(16 * 8 * 36.0 / 60) and ("mace", "rmd17") not in estimate.EPOCH_MINUTES
    assert sweeps.budget(SWEEP, ["lode"], ["dimers"])["unknown"] == ["lode on dimers (8 trials)"]
    total = sweeps.budget(SWEEP)
    assert total["gpu_hours"] == pytest.approx(sum(r[5] for r in total["rows"] if r[5] is not None)) and total["gpu_hours"] < sweeps.PREVIOUS_GPU_HOURS / 2
    assert sweeps.budget(SWEEP, ["lode"], ["dimers"], timing={("lode", "dimers"): 1.0})["gpu_hours"] == pytest.approx(8 * 300 / 60)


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
    assert tuning.grid("mace", "rmd17", "none", SWEEP) == [] and tuning.grid("hdnnp4g", "rmd17", "short", SWEEP) == []


def test_render_cli_prints_trials_and_budget(capsys):
    assert tuning.main(["--sweep-file", "--render", "--models", "mace", "--families", "qm9"]) == 0
    out = capsys.readouterr().out
    assert "mace on qm9" in out and "sw004" in out and "sw005" not in out and "24.0" in out and "[literature]" in out and "GPU-hours" in out
    assert tuning.main(["--sweep-file", "--render", "--models", "lode", "--families", "dimers", "--no-trials"]) == 0
    out = capsys.readouterr().out
    assert "NOT INCLUDED" in out and "sw000" not in out


def test_budget_cli_prints_the_table_the_lower_bound_and_the_saving(capsys):
    assert tuning.main(["--sweep-file", "--budget"]) == 0
    out = capsys.readouterr().out
    assert "LOWER BOUND" in out and "saving" in out and "NOT INCLUDED" in out and "sw000" not in out
    assert tuning.main(["--sweep-file", "--budget", "--models", "lode", "--families", "dimers", "--timing", "lode:dimers=2.0"]) == 0
    assert "LOWER BOUND 80 GPU-hours" in capsys.readouterr().out


def test_cli_requires_the_arguments_of_the_selection_mode():
    with pytest.raises(SystemExit):
        tuning.main([])
    with pytest.raises(SystemExit):
        tuning.main(["--render"])
