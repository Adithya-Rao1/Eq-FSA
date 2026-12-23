from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from baselines.report import aggregate as agg


def _ml(runs, phase, run, force, energy, per_atom=1.0, n=100):
    d = runs / phase / run
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"model": "x", "test": {"n_structures": n, "force_mae_meV_per_A": force, "energy_mae_meV": energy,
                                                                       "energy_mae_meV_per_atom": per_atom}, "val": None}))


def _classical(runs, run, force, rel, **extra):
    d = runs / "phase3_classical" / run
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"n_structures": 10, "energy_mae_meV": 5e6, "energy_relative_mae_meV": rel, "force_mae_meV_per_A": force,
                                                "n_structures_skipped": 0, "all_skipped": False, **extra}))


def test_run_names_are_parsed_including_hyphens_underscores_and_caps():
    p = agg.parse_run_name
    assert p("mace_rmd17-aspirin_rmd17_split_0_val50_s3") == {"model": "mace", "family": "rmd17", "instance": "aspirin", "seed": 3,
                                                               "export": "rmd17-aspirin_rmd17_split_0_val50"}
    assert p("allegro_md22-Ac-Ala3-NHMe_md22_fixed_s0")["instance"] == "Ac-Ala3-NHMe"
    assert p("gaff2_md22-AT-AT-CG-CG_md22_fixed_s1")["instance"] == "AT-AT-CG-CG"
    assert p("schnet_qm9_gilmer_110k_10k_rest_s2")["family"] == "qm9" and p("schnet_qm9_gilmer_110k_10k_rest_s2")["instance"] == "qm9"
    assert p("painn_ani1x_ani1x_group_n100000_cap_s4")["family"] == "ani1x"
    assert p("equiformerv2_spice_molecule_95_5_val5_s0")["family"] == "spice"
    assert p("unknownmodel_qm9_x_s0") is None and p("mace_nothing_s0") is None and p("mace_qm9") is None


def test_mean_and_sample_std_over_seeds_and_macro_over_molecules(tmp_path):
    runs = tmp_path / "runs"
    forces = {"aspirin": [10.0, 12.0, 14.0], "ethanol": [20.0, 20.0, 26.0]}
    for mol, vals in forces.items():
        for seed, v in enumerate(vals):
            _ml(runs, "phase2", f"mace_rmd17-{mol}_rmd17_split_0_val50_s{seed}", v, v * 2)
    rows, problems = agg.collect(str(runs))
    assert len(rows) == 6 and not problems
    inst = agg.per_instance(rows)
    asp = next(i for i in inst if i["instance"] == "aspirin")
    assert asp["force_mae_meV_per_A"] == 12.0 and math.isclose(asp["force_mae_meV_per_A_std"], 2.0) and asp["n_seeds"] == 3
    (m,) = agg.macro(rows, inst)
    per_seed = [(10 + 20) / 2, (12 + 20) / 2, (14 + 26) / 2]
    assert m["n_instances"] == 2 and m["n_seeds"] == 3
    assert math.isclose(m["force_mae_meV_per_A"], statistics.fmean(per_seed)) and math.isclose(m["force_mae_meV_per_A_std"], statistics.stdev(per_seed))


def test_macro_only_uses_seeds_present_for_every_molecule_and_says_so(tmp_path):
    runs = tmp_path / "runs"
    for seed in (0, 1):
        _ml(runs, "p", f"mace_rmd17-aspirin_rmd17_split_0_val50_s{seed}", 10.0 + seed, 1.0)
    _ml(runs, "p", "mace_rmd17-ethanol_rmd17_split_0_val50_s0", 30.0, 1.0)
    rows, _ = agg.collect(str(runs))
    inst = agg.per_instance(rows)
    (m,) = agg.macro(rows, inst)
    assert m["n_seeds"] == 1 and m["seeds_incomplete"] and m["force_mae_meV_per_A"] == (10.0 + 30.0) / 2
    gaps = agg.missing(inst, expected_seeds=3)
    assert any("aspirin" in g and "2/3" in g for g in gaps) and any("ethanol" in g and "1/3" in g for g in gaps)


def test_classical_runs_use_the_offset_removed_energy_and_skips_are_counted(tmp_path):
    runs = tmp_path / "runs"
    _classical(runs, "gaff2_rmd17-aspirin_rmd17_split_0_val50_s0", 467.0, 164.0)
    _classical(runs, "openff_md22-double-walled-nanotube_md22_fixed_s0", 0.0, 0.0, all_skipped=True, n_structures=0)
    rows, _ = agg.collect(str(runs))
    (g, o) = rows if rows[0]["model"] == "gaff2" else rows[::-1]
    assert g["classical"] and g["energy_mae_meV"] == 164.0 and g["force_mae_meV_per_A"] == 467.0   # not the 5e6 meV absolute number
    assert o["all_skipped"]
    inst = agg.per_instance(rows)
    assert [i["model"] for i in inst] == ["gaff2"]             # an all-skipped molecule is excluded, not scored as zero error


def test_unusable_files_are_reported_not_hidden(tmp_path):
    runs = tmp_path / "runs"
    (runs / "p" / "mace_qm9_gilmer_s0").mkdir(parents=True)
    (runs / "p" / "mace_qm9_gilmer_s0" / "metrics.json").write_text("{not json")
    (runs / "p" / "weird_dir").mkdir()
    (runs / "p" / "weird_dir" / "metrics.json").write_text("{}")
    _ml(runs, "p", "mace_qm9_gilmer_s1", 0.0, 5.0)
    rows, problems = agg.collect(str(runs))
    assert len(rows) == 1 and len(problems) == 2 and any("unreadable" in p for p in problems) and any("not recognized" in p for p in problems)


def test_write_reports_makes_csv_markdown_and_latex(tmp_path):
    runs = tmp_path / "runs"
    for model, f in (("mace", 20.0), ("schnet", 80.0)):
        for seed in range(2):
            _ml(runs, "p", f"{model}_ani1x_ani1x_group_n100000_s{seed}", f + seed, 300.0 + seed)
    _classical(runs, "gaff2_spice_molecule_95_5_val5_s0", 445.0, 150.0)
    summary = agg.write_reports(str(runs), str(tmp_path / "out"), expected_seeds=2)
    assert summary["n_runs"] == 5 and summary["problems"] == []
    out = tmp_path / "out"
    md = (out / "report.md").read_text()
    assert "| ani1x | MACE" not in md and "| ani1x | mace | 1 | 2 | 20.5 ± 0.7" in md
    assert "Missing seeds" in md and "gaff2 spice/spice: 1/2 seeds" in md and "†" in md
    tex = (out / "tables.tex").read_text()
    assert r"\begin{tabular}{lrr}" in tex and "MACE" in tex and "GAFF2" in tex and "ANI-1x" in tex
    assert (out / "per_run.csv").read_text().splitlines()[0].startswith("model,family,instance,seed")


def test_runs_of_other_experiments_are_counted_not_reported_as_unusable(tmp_path):
    runs = tmp_path / "runs"
    _ml(runs, "phase2_train_calibration", "mace_qm9_gilmer_s0", 0.0, 5.0)
    for phase, run in (("phase5_e2a", "E2a__mace__dimer_CC__s0"), ("phase5_e2f", "E2f__schnet__water__s1"), ("phase4_e4_heads", "solvation_schnet_freesolv_s0")):
        (runs / phase / run).mkdir(parents=True)
        (runs / phase / run / "metrics.json").write_text("{}")
    skipped: dict = {}
    rows, problems = agg.collect(str(runs), skipped)
    assert len(rows) == 1 and problems == []
    assert skipped == {"E2": (2, "python -m baselines.report.cli e2-tables"), "E4": (1, "python -m baselines.report.cli e4-tables")}
    summary = agg.write_reports(str(runs), str(tmp_path / "out"))
    assert summary["other_experiments"] == {"E2": 2, "E4": 1} and summary["problems"] == []
    assert "Runs of other experiments" in (tmp_path / "out" / "report.md").read_text()
