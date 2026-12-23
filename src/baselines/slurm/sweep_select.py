"""Selection from finished sweep trials: literature default unless a trial clearly beats it on validation error; writes the hparams files and an audit table. Stdlib only."""
from __future__ import annotations

import glob
import json
import os
import re
from typing import Callable, Optional

from baselines.slurm import sweeps

RUN = re.compile(r"^(?P<export>.+)_tune-(?P<tag>sw\d+)_s(?P<seed>\d+)$")
METRIC_KEYS = {"val_force_mae": "force_mae_meV_per_A", "val_energy_mae": "energy_mae_meV", "val_rmse": "rmse_kcal_per_mol"}
ALIASES = {"schnet": ("schnet_nocharge",), "painn": ("painn_nocharge",)}  # E2 no-charge rows are the base model with --charge none
E1_GROUPS = ("qm9", "rmd17", "md22", "ani1x", "spice")


def split_run_name(sweep: dict, run: str) -> Optional[tuple[str, str, str, int]]:
    """(model, group, tag, seed) of a tuning run directory name, or None."""
    model = next((m for m in sorted(sweep["models"], key=len, reverse=True) if run.startswith(m + "_")), None)
    m = RUN.match(run[len(model) + 1:]) if model else None
    if not m:
        return None
    prefixes = sorted(((p, g) for g, d in sweep["groups"].items() for p in {d["representative"].replace(":", "-"), d["representative"].replace(":", "_")}), key=lambda x: -len(x[0]))
    group = next((g for p, g in prefixes if m["export"] == p or m["export"].startswith(p + "_")), None)
    return (model, group, m["tag"], int(m["seed"])) if group else None


def collect(sweep: dict, runs_root: str, log: Callable = print) -> dict[tuple[str, str], dict[str, float]]:
    """{(model, group): {tag: validation metric}} of the finished seed-0 trials; unknown tags and unfinished runs are skipped."""
    found: dict[tuple[str, str], dict[str, float]] = {}
    for path in sorted(glob.glob(os.path.join(runs_root, "phase1b_tune", "*", "metrics.json"))):
        parsed = split_run_name(sweep, os.path.basename(os.path.dirname(path)))
        if parsed is None or parsed[3] != 0:
            continue
        model, group, tag, _ = parsed
        if group not in sweep["models"][model]["families"] or tag not in dict(sweeps.trials(sweep, model, group)):
            log(f"[sweep] {path}: {model} on {group} has no trial {tag}; ignored")
            continue
        with open(path) as f:
            val = (json.load(f) or {}).get("val") or {}
        value = val.get(METRIC_KEYS[sweep["groups"][group]["metric"]])
        if value is not None and value == value:
            found.setdefault((model, group), {})[tag] = value
    return found


def decide(sweep: dict, model: str, group: str, results: dict[str, float]) -> dict:
    """The audit row of one (model, group): literature, wrapper-default and best trial, relative improvement, decision and the flags to use."""
    listed = sweeps.trials_labeled(sweep, model, group)
    flags = {tag: p for tag, p, _ in listed}
    wrapper = next((tag for tag, _, label in listed if label == "wrapper_default"), None)
    sel = sweep["selection"]
    threshold = max(sel["min_improvement"], sel.get("seed_noise_relative") or 0.0)
    row = {"model": model, "group": group, "metric": sweep["groups"][group]["metric"], "finished": len(results), "total": len(listed), "threshold": threshold,
           "literature": {"tag": "sw000", "value": results.get("sw000"), "flags": flags["sw000"]},
           "wrapper_default": {"tag": wrapper, "value": results.get(wrapper), "flags": flags.get(wrapper)} if wrapper else None}
    best = min(results, key=results.get) if results else None
    row["best"] = {"tag": best, "value": results[best], "flags": flags[best]} if best else None
    if "sw000" not in results:
        return {**row, "improvement": None, "decision": "pending: the literature-default trial has not finished", "chosen": None}
    improvement = (results["sw000"] - results[best]) / results["sw000"] if results["sw000"] else 0.0
    switched = best != "sw000" and improvement > threshold
    return {**row, "improvement": improvement, "decision": f"switched to {best}" if switched else "kept literature default", "chosen": best if switched else "sw000",
            "chosen_flags": flags[best if switched else "sw000"]}


def _targets(sweep: dict, model: str, group: str) -> list[str]:
    instances = sweep["groups"][group]["instances"]
    return [f"{name}_{inst}.json" for name in (model, *(ALIASES.get(model, ()) if group not in E1_GROUPS else ())) for inst in instances]


def table(rows: list[dict]) -> str:
    def cell(x):
        return "-" if x is None else f"{x:.4g}"

    lines = ["| model | group | metric | finished | literature | wrapper default | best (tag) | improvement | decision |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        best, wd = r["best"], r["wrapper_default"]
        lines.append(f"| {r['model']} | {r['group']} | {r['metric']} | {r['finished']}/{r['total']} | {cell(r['literature']['value'])} | {cell(wd['value']) if wd else 'same'} | "
                     f"{cell(best['value']) if best else '-'} ({best['tag'] if best else '-'}) | {'-' if r['improvement'] is None else format(r['improvement'], '+.1%')} | {r['decision']} |")
    return "\n".join(lines)


def select(sweep: dict, runs_root: str, out_dir: str, production_epochs: Optional[int] = None, require_complete: bool = False, log: Callable = print) -> list[dict]:
    """Write <model>_<instance>.json for every decided (model, group) (and the no-charge aliases and the add-ons that inherit it), plus sweep_report.md and .json."""
    results = collect(sweep, runs_root, log)
    rows = [decide(sweep, m, g, r) for (m, g), r in sorted(results.items())]
    os.makedirs(out_dir, exist_ok=True)
    chosen: dict[tuple[str, str], dict] = {}
    for r in rows:
        if r["chosen"] is None or (require_complete and r["finished"] < r["total"]):
            log(f"[sweep] {r['model']} on {r['group']}: not written ({r['decision'] if r['chosen'] is None else 'unfinished trials with --require-complete'})")
            continue
        chosen[(r["model"], r["group"])] = r
    written: list[str] = []
    for (model, group), r in chosen.items():
        note = f"{r['decision']} on {sweep['groups'][group]['representative']} seed 0 ({r['finished']} of {r['total']} trials; {r['metric']} literature {r['literature']['value']:.4g}, chosen trial {r['chosen']})"
        for name in _targets(sweep, model, group):
            written.append(_write(out_dir, name, r["chosen_flags"], note, production_epochs))
    for model, m in sweep["models"].items():
        base = m.get("inherit_from")
        for (bm, group), r in chosen.items():
            if bm == base and group not in m["families"]:
                for name in _targets(sweep, model, group):
                    written.append(_write(out_dir, name, r["chosen_flags"], f"settings of {base} ({r['decision']}); {model} was not tuned on {group}", production_epochs))
    with open(os.path.join(out_dir, "sweep_report.json"), "w") as f:
        json.dump(rows, f, indent=1)
    with open(os.path.join(out_dir, "sweep_report.md"), "w") as f:
        f.write(table(rows) + "\n")
    for name in sorted(written):
        log(f"[sweep] wrote {name}")
    return rows


def _write(out_dir: str, name: str, args: dict, note: str, epochs: Optional[int]) -> str:
    content = {"args": args, "note": note, **({"epochs": epochs} if epochs is not None else {})}
    with open(os.path.join(out_dir, name), "w") as f:
        json.dump(content, f, indent=1)
    return name
