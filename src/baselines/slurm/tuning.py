from __future__ import annotations

# Grid per (model, family) on one representative instance; selection uses validation error only and recomputes the grid to map run tags back to flags. Stdlib only.

import glob
import itertools
import json
import os
import re
from typing import Optional

from baselines.slurm import addon_grids, standalone_grids, sweep_select, sweeps

REPRESENTATIVE = {"qm9": "qm9", "rmd17": "rmd17:aspirin", "md22": "md22:Ac-Ala3-NHMe", "ani1x": "ani1x", "spice": "spice"}
DEFAULT_LR = {"schnet": 1e-3, "painn": 1e-3, "nequip": 5e-3, "allegro": 5e-3, "mace": 1e-2, "equiformerv2": 4e-4}
ENERGY_FLAG = {"schnet": ("--energy-weight", 0.01), "painn": ("--energy-weight", 0.01), "nequip": ("--energy-coeff", 1.0),
               "allegro": ("--energy-coeff", 1.0), "mace": ("--energy-weight", 1.0), "equiformerv2": ("--energy-coeff", 20.0)}
for _model in addon_grids.ADDON_MODELS:  # an add-on trains with the learning rate and energy weight of its base model
    DEFAULT_LR[_model] = DEFAULT_LR[_model.partition("_")[0]]
    ENERGY_FLAG[_model] = ENERGY_FLAG[_model.partition("_")[0]]
for _model in standalone_grids.MODELS:  # the standalone wrappers all take --lr and --energy-weight; defaults are their argparse defaults
    DEFAULT_LR[_model] = 1e-3
ENERGY_FLAG.update({"hdnnp4g": ("--energy-weight", 1.0), "lode": ("--energy-weight", 10.0), "lorem": ("--energy-weight", 0.5)})
SCOPES = ("none", "short", "full")
LR_FACTORS = {"short": (0.5, 1.0, 2.0), "full": (0.25, 0.5, 1.0, 2.0)}
ENERGY_FACTORS = {"short": (1.0,), "full": (1.0, 0.1)}
DEFAULT_TUNE_EPOCHS = {"short": 3, "full": 10}


def _tag_number(x: float) -> str:
    return f"{x:.3g}".replace("-", "m").replace("+", "").replace(".", "p")


def grid(model: str, family: str, scope: str, sweep: Optional[dict] = None) -> list[tuple[str, dict]]:
    """[(tag, {flag: value})]; the untuned default comes first, so tuning can only match or beat it. A loaded sweep file replaces the built-in grid."""
    if scope == "none":
        return []
    if sweep is not None:
        return sweeps.trials(sweep, model, family) if family in sweep["models"].get(model, {}).get("families", ()) else []
    if scope not in SCOPES:
        raise ValueError(f"tune scope must be one of {SCOPES}, got {scope!r}")
    lr0 = DEFAULT_LR[model]
    flag, e0 = ENERGY_FLAG[model]
    energy_factors = (1.0,) if family == "qm9" else ENERGY_FACTORS[scope]
    out = []
    for lf, ef in itertools.product(LR_FACTORS[scope], energy_factors):
        args = {"--lr": lr0 * lf}
        if ef != 1.0:
            args[flag] = e0 * ef
        out.append((f"lr{_tag_number(lr0 * lf)}" + (f"_e{_tag_number(e0 * ef)}" if ef != 1.0 else ""), args))
    out.sort(key=lambda t: (t[0] != f"lr{_tag_number(lr0)}",))
    return out + addon_grids.points(model, scope) + standalone_grids.points(model, scope)


def skip_messages(models: Optional[tuple[str, ...]], datasets: Optional[tuple[str, ...]]) -> list[str]:
    """Why parts of a tuning request are skipped (no grid exists for them) instead of failing."""
    msgs = []
    skipped_sets = [d for d in datasets or () if d not in REPRESENTATIVE]
    if skipped_sets:
        msgs.append(f"no tuning grid for data sets {', '.join(skipped_sets)} (E2 and E4): missing a representative instance and a validation-error metric for each "
                    f"(protocol results are not validation errors) and a timing; pass --sweep-file to tune them, or train those phases with --epochs or <model>[_<data set key>].json in --hparams-dir")
    skipped_models = [m for m in models or () if m not in DEFAULT_LR]
    if skipped_models:
        msgs.append(f"no tuning grid for models {', '.join(skipped_models)}: E4 heads and no-charge rows take the settings of their backbone, so tune the backbone")
    return msgs


_TUNE_RUN = re.compile(r"^(?P<model>[a-z0-9]+(?:_les|_rsa|_ewald)?)_(?P<export>.+)_tune-(?P<tag>[^_]+(?:_e[^_]+)?)_s\d+$")


def select(runs_root: str, scope: str, out_dir: str, production_epochs: Optional[int] = None, log=print) -> dict[str, dict]:
    best: dict[tuple, tuple[float, str, dict]] = {}
    seen: dict[tuple, int] = {}
    for path in sorted(glob.glob(os.path.join(runs_root, "phase1b_tune", "*", "metrics.json"))):
        m = _TUNE_RUN.match(os.path.basename(os.path.dirname(path)))
        if not m:
            continue
        family = next((f for f in REPRESENTATIVE if m["export"] == f or m["export"].startswith((f + "_", f + "-"))), None)
        if family is None or m["model"] not in DEFAULT_LR:
            continue
        args = dict(grid(m["model"], family, scope)).get(m["tag"])
        if args is None:
            log(f"[tuning] {path}: tag {m['tag']!r} is not in the {scope} grid; ignored")
            continue
        with open(path) as f:
            val = (json.load(f) or {}).get("val")
        if not val:
            continue
        error = val.get("energy_mae_meV") if family == "qm9" else val.get("force_mae_meV_per_A")
        if error is None or error != error:
            continue
        key = (m["model"], family)
        seen[key] = seen.get(key, 0) + 1
        if key not in best or error < best[key][0]:
            best[key] = (error, m["tag"], args)
    written: dict[str, dict] = {}
    os.makedirs(out_dir, exist_ok=True)
    for (model, family), (error, tag, args) in sorted(best.items()):
        content = {"args": args, "note": f"tuned on {REPRESENTATIVE[family]} seed 0, best of {seen[(model, family)]} by validation error {error:.4g} (tag {tag})"}
        if production_epochs is not None:
            content["epochs"] = production_epochs
        name = f"{model}_{family}.json"
        with open(os.path.join(out_dir, name), "w") as f:
            json.dump(content, f, indent=1)
        written[name] = content
        log(f"[tuning] {name}: {tag} ({error:.4g}) of {seen[(model, family)]} finished runs")
    return written


def main(argv: Optional[list[str]] = None) -> int:
    import argparse
    p = argparse.ArgumentParser(description="Sweep tooling: render the sweep file and its budget, or decide from finished phase1b_tune runs and write <model>_<instance>.json hparams files (validation error only).")
    p.add_argument("--runs-root")
    p.add_argument("--out-dir", help="e.g. $HOME/scratch/tuning; pass it to campaign via --hparams-dir after the repo defaults")
    p.add_argument("--scope", choices=("short", "full"), help="legacy grid mode: the scope the tuning runs were launched with")
    p.add_argument("--production-epochs", type=int, default=None, help="epochs written into the files (the tuning runs use only a few)")
    p.add_argument("--sweep-file", nargs="?", const=sweeps.SWEEP_PATH, default=None, help="hyperparameter sweep definition (default config/hparam_sweeps.yaml)")
    p.add_argument("--render", action="store_true", help="print the trial list and the budget of the sweep file and exit")
    p.add_argument("--budget", action="store_true", help="print only the GPU-hour budget table and exit")
    p.add_argument("--timing", nargs="*", default=[], metavar="MODEL:GROUP=MIN", help="minutes per epoch added to the budget (measured values only)")
    p.add_argument("--require-complete", action="store_true", help="select mode: write no file for a (model, group) with unfinished trials")
    p.add_argument("--models", nargs="+", default=None, help="restrict --render and --budget to these models")
    p.add_argument("--families", nargs="+", default=None, help="restrict --render and --budget to these groups")
    p.add_argument("--no-trials", action="store_true", help="--render: print only the budget table")
    a = p.parse_args(argv)
    sweep = sweeps.load_sweep(a.sweep_file) if a.sweep_file else None
    if a.render or a.budget:
        if sweep is None:
            p.error("--render and --budget need --sweep-file")
        timing = {(k.partition(":")[0], k.partition(":")[2]): float(v) for k, _, v in (t.partition("=") for t in a.timing)}
        print(sweeps.budget_text(sweep, a.models, a.families, timing=timing) if a.budget else sweeps.render(sweep, a.models, a.families, show_trials=not a.no_trials, timing=timing))
        return 0
    if not (a.runs_root and a.out_dir and (a.scope or sweep)):
        p.error("--runs-root, --out-dir and --scope (or --sweep-file) are required unless --render or --budget")
    if sweep is not None:
        rows = sweep_select.select(sweep, a.runs_root, a.out_dir, a.production_epochs, a.require_complete)
        print(sweep_select.table(rows))
        print(f"[sweep] report in {a.out_dir}/sweep_report.md and sweep_report.json")
        return 0
    written = select(a.runs_root, a.scope, a.out_dir, a.production_epochs)
    print(f"[tuning] wrote {len(written)} file(s) to {a.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
