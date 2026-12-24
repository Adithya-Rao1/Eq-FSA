from __future__ import annotations

# ML metrics.json carry model/dataset/seed; classical ones are flat with no dataset key, so family and instance come from the run directory name. Stdlib only.

import argparse
import csv
import glob
import json
import math
import os
import re
import statistics
from typing import Optional

ML_MODELS = ("schnet", "painn", "nequip", "allegro", "mace", "equiformerv2")
CLASSICAL_MODELS = ("gaff2", "openff")
FAMILIES = ("qm9", "rmd17", "md22", "ani1x", "spice")
MODEL_LABEL = {"schnet": "SchNet", "painn": "PaiNN", "nequip": "NequIP", "allegro": "Allegro", "mace": "MACE", "equiformerv2": "EquiformerV2",
               "gaff2": "GAFF2", "openff": "OpenFF"}
# (column, test key, classical key): a classical force field has an arbitrary energy zero, so it is scored offset-removed (energy_relative_*), marked † in tables.
METRICS = (
    ("energy_mae_meV", "energy_mae_meV", "energy_relative_mae_meV"),
    ("energy_mae_meV_per_atom", "energy_mae_meV_per_atom", None),
    ("force_mae_meV_per_A", "force_mae_meV_per_A", "force_mae_meV_per_A"),
)
_RUN_RE = re.compile(r"^(?P<model>[a-z0-9]+)_(?P<export>.+)_s(?P<seed>\d+)$")
_INSTANCE_RES = {"rmd17": re.compile(r"^rmd17-(?P<name>.+?)_rmd17_split"), "md22": re.compile(r"^md22-(?P<name>.+?)_md22_")}


OTHER_EXPERIMENTS = (
    ("phase5_e2", "E2", "python -m baselines.report.cli e2-tables"),
    ("phase4_e4", "E4", "python -m baselines.report.cli e4-tables"),
    ("phase5_e3", "E3 (deferred)", None),
    ("phase5_e5", "E5 (deferred)", None),
)


def other_experiment(phase_dir: str) -> Optional[tuple[str, Optional[str]]]:
    """(label, report command) when a phase directory belongs to an experiment other than E1, whose runs this table does not cover."""
    return next(((label, cmd) for prefix, label, cmd in OTHER_EXPERIMENTS if phase_dir.startswith(prefix)), None)


def parse_run_name(name: str) -> Optional[dict]:
    m = _RUN_RE.match(name)
    if not m or m["model"] not in ML_MODELS + CLASSICAL_MODELS:
        return None
    export = m["export"]
    family = next((f for f in FAMILIES if export == f or export.startswith((f + "_", f + "-"))), None)
    if family is None:
        return None
    pattern = _INSTANCE_RES.get(family)
    instance = pattern.match(export)["name"] if pattern and pattern.match(export) else family
    return {"model": m["model"], "family": family, "instance": instance, "seed": int(m["seed"]), "export": export}


def collect(runs_root: str, skipped: Optional[dict] = None) -> tuple[list[dict], list[str]]:
    """skipped, when given, receives {label: (count, report command)} for runs of experiments other than E1."""
    rows, problems = [], []
    for path in sorted(glob.glob(os.path.join(runs_root, "*", "*", "metrics.json"))):
        phase = os.path.basename(os.path.dirname(os.path.dirname(path)))
        if phase.startswith("phase1b"):
            continue
        other = other_experiment(phase)
        if other is not None:
            if skipped is not None:
                skipped[other[0]] = (skipped.get(other[0], (0, other[1]))[0] + 1, other[1])
            continue
        run = os.path.basename(os.path.dirname(path))
        info = parse_run_name(run)
        if info is None:
            problems.append(f"{path}: run name not recognized")
            continue
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            problems.append(f"{path}: unreadable ({e})")
            continue
        classical = info["model"] in CLASSICAL_MODELS
        test = data if classical else data.get("test")
        if not isinstance(test, dict):
            problems.append(f"{path}: no test metrics")
            continue
        row = {**info, "run": run, "path": path, "classical": classical, "n_test": test.get("n_structures", test.get("n_structures_total")),
               "n_skipped": test.get("n_structures_skipped", 0), "all_skipped": bool(test.get("all_skipped")),
               "eval_time_s": data.get("eval_time_s"), "git_sha": (data.get("provenance") or {}).get("git_sha"),
               "image_digest": (data.get("provenance") or {}).get("image_digest")}
        for column, key, classical_key in METRICS:
            row[column] = test.get(classical_key if classical else key)
        rows.append(row)
    return rows, problems


def _mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else float("nan"))


def per_instance(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["all_skipped"]:
            continue
        groups.setdefault((r["model"], r["family"], r["instance"]), []).append(r)
    out = []
    for (model, family, instance), members in sorted(groups.items()):
        row = {"model": model, "family": family, "instance": instance, "n_seeds": len({m["seed"] for m in members}),
               "seeds": sorted({m["seed"] for m in members}), "n_test": members[0]["n_test"], "classical": members[0]["classical"],
               "n_skipped": max(m["n_skipped"] for m in members)}
        for column, _, _ in METRICS:
            values = [m[column] for m in members if m[column] is not None and math.isfinite(m[column])]
            row[column], row[column + "_std"] = _mean_std(values) if values else (float("nan"), float("nan"))
        out.append(row)
    return out


def macro(rows: list[dict], instances: list[dict]) -> list[dict]:
    """Macro-average over a family's instances per seed, using only seeds present for EVERY instance so a half-finished seed never skews the mean."""
    by_group: dict[tuple, list[dict]] = {}
    for inst in instances:
        by_group.setdefault((inst["model"], inst["family"]), []).append(inst)
    out = []
    for (model, family), members in sorted(by_group.items()):
        seed_sets = [set(m["seeds"]) for m in members]
        common = sorted(set.intersection(*seed_sets))
        row = {"model": model, "family": family, "n_instances": len(members), "n_seeds": len(common), "classical": members[0]["classical"],
               "seeds_incomplete": any(s != set.union(*seed_sets) for s in seed_sets)}
        for column, _, _ in METRICS:
            per_seed = []
            for seed in common:
                vals = [r[column] for r in rows if (r["model"], r["family"], r["seed"]) == (model, family, seed) and not r["all_skipped"]
                        and r[column] is not None and math.isfinite(r[column])]
                if len(vals) == len(members):
                    per_seed.append(statistics.fmean(vals))
            row[column], row[column + "_std"] = _mean_std(per_seed) if per_seed else (float("nan"), float("nan"))
        out.append(row)
    return out


def missing(instances: list[dict], expected_seeds: int) -> list[str]:
    return [f"{i['model']} {i['family']}/{i['instance']}: {i['n_seeds']}/{expected_seeds} seeds (have {i['seeds']})"
            for i in instances if i["n_seeds"] < expected_seeds]


def _fmt(mean: float, std: float, digits: int = 1) -> str:
    if not math.isfinite(mean):
        return "–"
    return f"{mean:.{digits}f}" if not math.isfinite(std) else f"{mean:.{digits}f} ± {std:.{digits}f}"


def markdown_table(rows: list[dict], columns: list[tuple[str, str]], lead: list[str]) -> str:
    header = lead + [label for _, label in columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        cells = [str(r.get(k, "")) for k in lead]
        for key, _ in columns:
            dagger = "†" if key == "energy_mae_meV" and r.get("classical") else ""
            cells.append(_fmt(r[key], r[key + "_std"]) + dagger)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def latex_table(macro_rows: list[dict], key: str, caption: str) -> str:
    families = [f for f in FAMILIES if any(r["family"] == f for r in macro_rows)]
    models = [m for m in ML_MODELS + CLASSICAL_MODELS if any(r["model"] == m for r in macro_rows)]
    lookup = {(r["model"], r["family"]): r for r in macro_rows}
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", r"\begin{tabular}{l" + "r" * len(families) + "}", r"\toprule",
             "Model & " + " & ".join(f.upper() if f != "ani1x" else "ANI-1x" for f in families) + r" \\", r"\midrule"]
    for model in models:
        cells = []
        for fam in families:
            r = lookup.get((model, fam))
            cells.append("--" if r is None or not math.isfinite(r[key]) else
                         (f"${r[key]:.1f}\\pm{r[key + '_std']:.1f}$" if math.isfinite(r[key + "_std"]) else f"${r[key]:.1f}$"))
        lines.append(f"{MODEL_LABEL[model]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def write_reports(runs_root: str, out_dir: str, expected_seeds: int = 5) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    skipped: dict = {}
    rows, problems = collect(runs_root, skipped)
    instances = per_instance(rows)
    macros = macro(rows, instances)
    gaps = missing(instances, expected_seeds)
    with open(os.path.join(out_dir, "per_run.csv"), "w", newline="") as f:
        fields = ["model", "family", "instance", "seed", "n_test", "n_skipped", "all_skipped", "eval_time_s", "run"] + [c for c, _, _ in METRICS]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    columns = [("force_mae_meV_per_A", "force MAE (meV/Å)"), ("energy_mae_meV", "energy MAE (meV)"),
               ("energy_mae_meV_per_atom", "energy MAE (meV/atom)")]
    md = ["# Baseline benchmark", "", "Mean ± sample std over seeds, test set. † classical energy is offset-removed (energy_relative_mae).", "",
          "## Macro average over instances", "", markdown_table(macros, columns, ["family", "model", "n_instances", "n_seeds"]), "",
          "## Per instance", "", markdown_table(instances, columns, ["family", "instance", "model", "n_seeds"]), ""]
    if gaps:
        md += ["## Missing seeds", ""] + [f"- {g}" for g in gaps] + [""]
    if skipped:
        md += ["## Runs of other experiments (not in this E1 table)", ""] + [f"- {label}: {n} run(s)" + (f"; tables with `{cmd}`" if cmd else "") for label, (n, cmd) in sorted(skipped.items())] + [""]
    if problems:
        md += ["## Unusable files", ""] + [f"- {p}" for p in problems] + [""]
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write("\n".join(md))
    with open(os.path.join(out_dir, "tables.tex"), "w") as f:
        f.write(latex_table(macros, "force_mae_meV_per_A", "Test force MAE (meV/\\AA), mean $\\pm$ std over seeds; macro average over molecules for rMD17 and MD22.") + "\n\n")
        f.write(latex_table(macros, "energy_mae_meV", "Test energy MAE (meV), mean $\\pm$ std over seeds; classical force fields after removing the constant energy offset.") + "\n")
    return {"n_runs": len(rows), "n_groups": len(instances), "missing": gaps, "problems": problems, "other_experiments": {k: v[0] for k, v in skipped.items()}, "out_dir": out_dir}


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Aggregate metrics.json files of the baseline benchmark into tables.")
    p.add_argument("--runs-root", required=True, help="e.g. $HOME/scratch/runs (contains <phase>/<run>/metrics.json)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--expected-seeds", type=int, default=5, help="groups with fewer seeds are listed as missing")
    a = p.parse_args(argv)
    summary = write_reports(a.runs_root, a.out_dir, a.expected_seeds)
    print(f"[aggregate] {summary['n_runs']} run(s), {summary['n_groups']} (model, instance) group(s); "
          f"{len(summary['missing'])} short of {a.expected_seeds} seeds, {len(summary['problems'])} unusable file(s); wrote {summary['out_dir']}")
    for label, n in sorted(summary["other_experiments"].items()):
        print(f"[aggregate] {n} {label} run(s) not in this table (see report.md)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
