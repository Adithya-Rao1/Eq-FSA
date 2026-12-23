"""Hyperparameter sweep definitions (config/hparam_sweeps.yaml): validation, the literature-centered trial lists and the GPU-hour arithmetic. Needs PyYAML only when a sweep file is loaded."""
from __future__ import annotations

import os
from typing import Optional

SWEEP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "hparam_sweeps.yaml")
SOURCE_STATUS = ("read", "unverified")
AXIS_STATUS = ("verified", "partial", "wrapper_default")  # wrapper_default: no literature value, the wrapper's own default is trial 0
METRICS = ("val_energy_mae", "val_force_mae", "val_rmse")
PREVIOUS_GPU_HOURS = 408  # first sweep proposal (16 or 12 random trials per model and group), measured rows only


def load_sweep(path: str = SWEEP_PATH) -> dict:
    import yaml

    with open(path) as f:
        sweep = yaml.safe_load(f)
    validate(sweep)
    return sweep


def _check_axis(where: str, axis: dict, groups: dict, sources: dict) -> list[str]:
    errs = []
    flag, lit, status = axis.get("flag"), axis.get("lit_families") or [], axis.get("status")
    if not (isinstance(flag, str) and flag.startswith("--")):
        errs.append(f"{where}: flag must start with --, got {flag!r}")
    if "wrapper_default" not in axis:
        errs.append(f"{where}: wrapper_default missing")
    if status not in AXIS_STATUS:
        errs.append(f"{where}: status must be one of {AXIS_STATUS}")
    if lit and "default" not in axis:
        errs.append(f"{where}: lit_families needs the literature default")
    if (lit and status == "wrapper_default") or (not lit and status in ("verified", "partial")):
        errs.append(f"{where}: status {status} does not match lit_families {lit}")
    for fam in [*lit, *axis.get("families", []), *axis.get("by_family", {})]:
        if fam not in groups:
            errs.append(f"{where}: unknown family {fam!r}")
    if lit and not axis.get("sources"):
        errs.append(f"{where}: a literature default needs sources")
    for ref in axis.get("sources") or []:
        if ref not in sources:
            errs.append(f"{where}: unknown source {ref!r}")
        elif lit and sources[ref]["status"] != "read":
            errs.append(f"{where}: a literature default cites {ref!r}, which was not read")
    if any(not isinstance(f, (int, float)) or isinstance(f, bool) or f <= 0 for f in axis.get("factors") or []):
        errs.append(f"{where}: factors must be positive numbers")
    return errs


def validate(sweep: dict) -> None:
    errs: list[str] = []
    if sweep.get("schema_version") != 1:
        errs.append("schema_version must be 1")
    sources, groups, models = sweep.get("sources") or {}, sweep.get("groups") or {}, sweep.get("models") or {}
    sel = sweep.get("selection") or {}
    if not (isinstance(sel.get("min_improvement"), float) and 0 < sel["min_improvement"] < 1) or sel.get("tie") != "literature_default":
        errs.append("selection: min_improvement must be a fraction in (0, 1) and tie must be literature_default")
    for sid, s in sources.items():
        if s.get("status") not in SOURCE_STATUS or not s.get("citation") or not s.get("locator"):
            errs.append(f"source {sid}: needs citation, locator and status in {SOURCE_STATUS}")
    owner: dict[str, str] = {}
    for name, g in groups.items():
        if g.get("metric") not in METRICS:
            errs.append(f"group {name}: metric must be one of {METRICS}")
        if not g.get("representative") or not g.get("instances"):
            errs.append(f"group {name}: representative and instances are required")
        for inst in g.get("instances", []):
            if owner.setdefault(inst, name) != name:
                errs.append(f"group {name}: instance {inst!r} also belongs to {owner[inst]}")
        if sum(k in g for k in ("epochs", "steps")) != 1 or not isinstance(g.get("epochs", g.get("steps")), int) or g.get("epochs", g.get("steps")) <= 0:
            errs.append(f"group {name}: exactly one positive integer of epochs or steps")
    for model, m in models.items():
        axes = m.get("axes") or []
        flags = [a.get("flag") for a in axes]
        if not axes or len(set(flags)) != len(flags):
            errs.append(f"model {model}: axes missing or duplicate flags")
        for a in axes:
            errs += _check_axis(f"model {model} axis {a.get('flag')}", a, groups, sources)
        if not m.get("families") or any(f not in groups for f in m["families"]):
            errs.append(f"model {model}: families missing or unknown")
        for key in ("max_trials", "previous_trials"):
            if not (isinstance(m.get(key), int) and m[key] >= 1):
                errs.append(f"model {model}: {key} must be an integer >= 1")
        for fam, limit in (m.get("trial_caps") or {}).items():
            if fam not in groups or not (isinstance(limit, int) and limit >= 1):
                errs.append(f"model {model}: bad trial cap {fam}: {limit}")
        for combo in m.get("combined", []):
            if set(combo) - set(flags):
                errs.append(f"model {model}: combined step uses flags {sorted(set(combo) - set(flags))} outside the axes")
        if m.get("inherit_from") and m["inherit_from"] not in models:
            errs.append(f"model {model}: inherit_from {m['inherit_from']!r} is not a model of the file")
    if errs:
        raise ValueError("invalid sweep file:\n" + "\n".join(errs))


def effective(axis: dict, family: str) -> tuple:
    """(value, basis) of the axis in a group: the literature default inside lit_families, else the wrapper default."""
    if family in (axis.get("lit_families") or []):
        return axis.get("by_family", {}).get(family, axis["default"]), "literature"
    return axis["wrapper_default"], "wrapper_default"


def axes_for(sweep: dict, model: str, family: str) -> list[dict]:
    return [a for a in sweep["models"][model]["axes"] if not a.get("families") or family in a["families"]]


def _scale(base, factor):
    return max(1, round(base * factor)) if isinstance(base, int) else float(f"{base * factor:.3g}")


def neighbors(axis: dict, base) -> list:
    """Values to try one at a time around base: factors times base (ints stay ints), then the absolute alternatives; base itself is never listed."""
    numeric = isinstance(base, (int, float)) and not isinstance(base, bool)
    out = [_scale(base, f) for f in axis.get("factors", [])] if numeric else []
    out += list(axis.get("alternatives", []))
    return [v for i, v in enumerate(out) if v != base and v not in out[:i]]


def cap(sweep: dict, model: str, family: str) -> int:
    m = sweep["models"][model]
    return (m.get("trial_caps") or {}).get(family, m["max_trials"])


def trials_labeled(sweep: dict, model: str, family: str) -> list[tuple[str, dict, str]]:
    """[(tag, {flag: value}, label)]: the literature default (sw000), the wrapper default where it differs, whole one-at-a-time axes while they fit under the cap, then the combined steps."""
    axes = axes_for(sweep, model, family)
    lit = {a["flag"]: effective(a, family)[0] for a in axes}
    wrapper = {a["flag"]: a["wrapper_default"] for a in axes}
    points = [(lit, "literature")] + ([(wrapper, "wrapper_default")] if wrapper != lit else [])
    limit = cap(sweep, model, family)

    def add(candidates: list[tuple[dict, str]]) -> None:
        fresh = [(p, label) for i, (p, label) in enumerate(candidates) if all(p != q for q, _ in points) and all(p != q for q, _ in candidates[:i])]
        if fresh and len(points) + len(fresh) <= limit:
            points.extend(fresh)

    for a in axes:
        add([({**lit, a["flag"]: v}, f"{a['flag']} {v}") for v in neighbors(a, lit[a["flag"]])])
    for combo in sweep["models"][model].get("combined", []):
        if set(combo) <= set(lit):
            add([({**lit, **{f: _scale(lit[f], x) for f, x in combo.items()}}, "combined " + " ".join(f"{f} x{x}" for f, x in combo.items()))])
    return [(f"sw{i:03d}", p, label) for i, (p, label) in enumerate(points)]


def trials(sweep: dict, model: str, family: str) -> list[tuple[str, dict]]:
    return [(tag, p) for tag, p, _ in trials_labeled(sweep, model, family)]


def n_trials(sweep: dict, model: str, family: str) -> int:
    return len(trials_labeled(sweep, model, family))


def group_of(sweep: dict, instance: str) -> Optional[str]:
    return next((g for g, d in sweep["groups"].items() if instance in d["instances"]), None)


def budget(sweep: dict, models: Optional[list[str]] = None, families: Optional[list[str]] = None, gpus: int = 8, timing: Optional[dict] = None) -> dict:
    """Trials, epochs and GPU-hours per (model, group) at the repo's measured minutes per epoch; unknown timings are listed, never guessed. old_hours is the first proposal's trial counts on the same timed rows."""
    from baselines.slurm import estimate

    timings = {**{k: v for k, v in estimate.placeholder_timings(estimate.EPOCH_MINUTES).items() if k[0] in estimate.ADDON_MODELS}, **estimate.EPOCH_MINUTES, **(timing or {})}
    rows, unknown, total, old = [], [], 0.0, 0.0
    seeds = len(sweep["scope"]["seeds"])
    for model, m in sweep["models"].items():
        for family in m["families"]:
            if (models and model not in models) or (families and family not in families):
                continue
            n, g = n_trials(sweep, model, family) * seeds, sweep["groups"][family]
            epochs, minutes = g.get("epochs"), timings.get((model, family))
            if epochs is None or minutes is None:
                unknown.append(f"{model} on {family} ({n} trials)")
                rows.append((model, family, n, epochs or g["steps"], None, None))
                continue
            hours = n * epochs * minutes / 60
            total += hours
            old += m["previous_trials"] * seeds * epochs * minutes / 60
            rows.append((model, family, n, epochs, minutes, hours))
    return {"rows": rows, "unknown": unknown, "gpu_hours": total, "old_hours": old, "wall_hours": total / max(1, gpus)}


def budget_text(sweep: dict, models: Optional[list[str]] = None, families: Optional[list[str]] = None, gpus: int = 8, timing: Optional[dict] = None) -> str:
    from baselines.slurm import estimate

    b = budget(sweep, models, families, gpus, timing)
    lines = [f"{'model':24}{'group':16}{'trials':>7}{'epochs':>8}{'min/epoch':>11}{'GPU-hours':>11}"]
    lines += [f"{m + ('*' if m in estimate.ADDON_MODELS else ''):24}{f:16}{n:>7}{e:>8}{('%.1f' % mi) if mi is not None else '?':>11}{('%.1f' % h) if h is not None else '?':>11}" for m, f, n, e, mi, h in b["rows"]]
    lines.append(f"LOWER BOUND {b['gpu_hours']:.0f} GPU-hours = {b['wall_hours'] / 24:.1f} days on {gpus} GPUs (perfect packing), rows with a measured timing only; * add-on minutes are the repo's placeholders")
    lines.append(f"same timed rows with the first proposal's trial counts: {b['old_hours']:.0f} GPU-hours (that proposal's own total was {PREVIOUS_GPU_HOURS}); saving {b['old_hours'] - b['gpu_hours']:.0f}")
    if b["unknown"]:
        missing: dict[str, list[str]] = {}
        for item in b["unknown"]:
            model, _, rest = item.partition(" on ")
            missing.setdefault(model, []).append(rest.partition(" ")[0])
        lines.append("NOT INCLUDED (no measured timing): " + "; ".join(f"{m}: {', '.join(f)}" for m, f in missing.items()))
    return "\n".join(lines)


def render(sweep: dict, models: Optional[list[str]] = None, families: Optional[list[str]] = None, show_trials: bool = True, gpus: int = 8, timing: Optional[dict] = None) -> str:
    lines = []
    for model, m in sweep["models"].items():
        for family in m["families"]:
            if (models and model not in models) or (families and family not in families):
                continue
            g = sweep["groups"][family]
            lines.append(f"{model} on {family} ({g['representative']}, selection by {g['metric']}): {n_trials(sweep, model, family)} trials of {g.get('epochs', g.get('steps'))} {'epochs' if 'epochs' in g else 'steps'}")
            if show_trials:
                lines += [f"  {tag}  [{label}]  " + " ".join(f"{k} {v}" for k, v in p.items()) for tag, p, label in trials_labeled(sweep, model, family)]
    return "\n".join([*lines, budget_text(sweep, models, families, gpus, timing)])
