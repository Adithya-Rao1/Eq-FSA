"""Hyperparameter sweep definitions (config/hparam_sweeps.yaml): validation, deterministic trial lists, trial and GPU-hour arithmetic. Needs PyYAML only when a sweep file is loaded."""
from __future__ import annotations

import hashlib
import math
import os
import random
from typing import Optional

SWEEP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "hparam_sweeps.yaml")
DISTS = ("loguniform", "uniform", "intuniform", "categorical")
SOURCE_STATUS = ("read", "unverified")
AXIS_STATUS = ("verified", "partial", "unverified")  # verified: every value is in a read source; partial: the default or center is, the range edges are ours
METRICS = ("val_energy_mae", "val_force_mae", "val_rmse")


def load_sweep(path: str = SWEEP_PATH) -> dict:
    import yaml

    with open(path) as f:
        sweep = yaml.safe_load(f)
    validate(sweep)
    return sweep


def _check_axis(where: str, axis: dict, groups: dict, sources: dict) -> list[str]:
    errs = []
    flag, dist = axis.get("flag"), axis.get("dist")
    if not (isinstance(flag, str) and flag.startswith("--")):
        errs.append(f"{where}: flag must start with --, got {flag!r}")
    if dist not in DISTS:
        return errs + [f"{where}: dist must be one of {DISTS}, got {dist!r}"]
    if dist == "categorical":
        values = axis.get("values")
        if not isinstance(values, list) or len(values) < 2 or len({repr(v) for v in values}) != len(values):
            errs.append(f"{where}: categorical needs a list of at least two distinct values")
        elif axis.get("default") not in values:
            errs.append(f"{where}: default {axis.get('default')!r} is not one of the values {values}")
    else:
        low, high, default = axis.get("low"), axis.get("high"), axis.get("default")
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (low, high, default)):
            errs.append(f"{where}: {dist} needs numeric low, high and default")
        elif not low < high:
            errs.append(f"{where}: low {low} must be below high {high}")
        elif dist == "loguniform" and low <= 0:
            errs.append(f"{where}: loguniform needs low > 0")
        elif not low <= default <= high:
            errs.append(f"{where}: default {default} outside [{low}, {high}]")
    for fam in axis.get("families", []):
        if fam not in groups:
            errs.append(f"{where}: unknown family {fam!r}")
    refs = axis.get("sources") or []
    if axis.get("status") not in AXIS_STATUS:
        errs.append(f"{where}: status must be one of {AXIS_STATUS}")
    if axis.get("status") in ("verified", "partial") and not refs:
        errs.append(f"{where}: a {axis.get('status')} range needs sources")
    for ref in refs:
        if ref not in sources:
            errs.append(f"{where}: unknown source {ref!r}")
        elif axis.get("status") in ("verified", "partial") and sources[ref]["status"] != "read":
            errs.append(f"{where}: a {axis.get('status')} range cites {ref!r}, which was not read")
    return errs


def validate(sweep: dict) -> None:
    errs: list[str] = []
    if sweep.get("schema_version") != 1:
        errs.append("schema_version must be 1")
    sources, groups, models = sweep.get("sources") or {}, sweep.get("groups") or {}, sweep.get("models") or {}
    for sid, s in sources.items():
        if s.get("status") not in SOURCE_STATUS or not s.get("citation") or not s.get("locator"):
            errs.append(f"source {sid}: needs citation, locator and status in {SOURCE_STATUS}")
    for name, g in groups.items():
        if g.get("metric") not in METRICS:
            errs.append(f"group {name}: metric must be one of {METRICS}")
        if not g.get("representative"):
            errs.append(f"group {name}: representative instance missing")
        if sum(k in g for k in ("epochs", "steps")) != 1 or not isinstance(g.get("epochs", g.get("steps")), int) or g.get("epochs", g.get("steps")) <= 0:
            errs.append(f"group {name}: exactly one positive integer of epochs or steps")
    for model, m in models.items():
        if m.get("search") not in ("random", "grid"):
            errs.append(f"model {model}: search must be random or grid")
        axes = m.get("axes") or []
        if not axes:
            errs.append(f"model {model}: no axes")
        flags = [a.get("flag") for a in axes]
        for a in axes:
            errs += _check_axis(f"model {model} axis {a.get('flag')}", a, groups, sources)
        for fam in m.get("families", []):
            if fam not in groups:
                errs.append(f"model {model}: unknown family {fam!r}")
        if not m.get("families"):
            errs.append(f"model {model}: families missing")
        if m.get("search") == "random" and not (isinstance(m.get("trials"), int) and m["trials"] >= 1):
            errs.append(f"model {model}: random search needs trials >= 1")
        if m.get("search") == "grid" and any(a.get("dist") != "categorical" for a in axes):
            errs.append(f"model {model}: grid search needs categorical axes only")
        for anchor in m.get("anchors", []):
            bad = set(anchor.get("flags", {})) - set(flags)
            if bad or not anchor.get("source") or anchor["source"] not in sources:
                errs.append(f"model {model}: anchor {anchor.get('name')!r} uses flags {sorted(bad)} outside the axes or an unknown source")
    if errs:
        raise ValueError("invalid sweep file:\n" + "\n".join(errs))


def _sample(axis: dict, rng: random.Random):
    dist = axis["dist"]
    if dist == "categorical":
        return rng.choice(axis["values"])
    lo, hi = axis["low"], axis["high"]
    if dist == "loguniform":
        return float(f"{math.exp(rng.uniform(math.log(lo), math.log(hi))):.3g}")
    if dist == "uniform":
        return float(f"{rng.uniform(lo, hi):.3g}")
    return rng.randint(int(lo), int(hi))


def axes_for(sweep: dict, model: str, family: str) -> list[dict]:
    return [a for a in sweep["models"][model]["axes"] if not a.get("families") or family in a["families"]]


def n_trials(sweep: dict, model: str, family: str) -> int:
    m = sweep["models"][model]
    if m["search"] == "grid":
        return math.prod(len(a["values"]) for a in axes_for(sweep, model, family))
    return m["trials"]


def trials(sweep: dict, model: str, family: str) -> list[tuple[str, dict]]:
    """[(tag, {flag: value})]: the defaults first, then the literature anchors, then random draws (or the full grid); deterministic in (seed, model, family)."""
    m = sweep["models"][model]
    axes = axes_for(sweep, model, family)
    defaults = {a["flag"]: a["default"] for a in axes}
    if m["search"] == "grid":
        import itertools

        points = [dict(zip((a["flag"] for a in axes), combo)) for combo in itertools.product(*(a["values"] for a in axes))]
        points.sort(key=lambda p: p != defaults)
    else:
        points, seen, flags = [defaults], {repr(sorted(defaults.items()))}, set(defaults)
        for anchor in m.get("anchors", []):
            p = {**defaults, **{k: v for k, v in anchor["flags"].items() if k in flags}}
            if (not anchor.get("families") or family in anchor["families"]) and repr(sorted(p.items())) not in seen:
                seen.add(repr(sorted(p.items())))
                points.append(p)
        rng = random.Random(int(hashlib.sha256(f"{sweep['seed']}:{model}:{family}".encode()).hexdigest()[:8], 16))
        points = points[:m["trials"]]
        tries = 0
        while len(points) < m["trials"] and tries < 100 * m["trials"]:
            tries += 1
            p = {a["flag"]: _sample(a, rng) for a in axes}
            if repr(sorted(p.items())) not in seen:
                seen.add(repr(sorted(p.items())))
                points.append(p)
    return [(f"sw{i:03d}", p) for i, p in enumerate(points)]


def budget(sweep: dict, models: Optional[list[str]] = None, families: Optional[list[str]] = None, gpus: int = 8) -> dict:
    """Trials, epochs and GPU-hours per (model, family) at the repo's measured minutes per epoch; unknown timings are listed, not guessed."""
    from baselines.slurm import estimate

    timings = {**{k: v for k, v in estimate.placeholder_timings(estimate.EPOCH_MINUTES).items() if k[0] in estimate.ADDON_MODELS}, **estimate.EPOCH_MINUTES}
    rows, unknown, total = [], [], 0.0
    seeds = len(sweep["scope"]["seeds"])
    for model in models or list(sweep["models"]):
        for family in families or sweep["models"][model]["families"]:
            if family not in sweep["models"][model]["families"]:
                continue
            n, g = n_trials(sweep, model, family) * seeds, sweep["groups"][family]
            epochs = g.get("epochs")
            minutes = timings.get((model, family))
            if epochs is None or minutes is None:
                unknown.append(f"{model} on {family} ({n} trials)")
                rows.append((model, family, n, epochs or g["steps"], None, None))
                continue
            hours = n * epochs * minutes / 60
            total += hours
            rows.append((model, family, n, epochs, minutes, hours))
    return {"rows": rows, "unknown": unknown, "gpu_hours": total, "wall_hours": total / max(1, gpus)}


def render(sweep: dict, models: Optional[list[str]] = None, families: Optional[list[str]] = None, show_trials: bool = True, gpus: int = 8) -> str:
    from baselines.slurm import estimate

    lines = []
    for model in models or list(sweep["models"]):
        for family in families or sweep["models"][model]["families"]:
            if family not in sweep["models"][model]["families"]:
                continue
            g = sweep["groups"][family]
            lines.append(f"{model} on {family} ({g['representative']}, selection by {g['metric']}): {n_trials(sweep, model, family)} trials of {g.get('epochs', g.get('steps'))} {'epochs' if 'epochs' in g else 'steps'}")
            if show_trials:
                lines += [f"  {tag}  " + " ".join(f"{k} {v}" for k, v in p.items()) for tag, p in trials(sweep, model, family)]
    b = budget(sweep, models, families, gpus)
    lines.append(f"{'model':24}{'family':16}{'trials':>7}{'epochs':>8}{'min/epoch':>11}{'GPU-hours':>11}")
    lines += [f"{m + ('*' if m in estimate.ADDON_MODELS else ''):24}{f:16}{n:>7}{e:>8}{('%.1f' % mi) if mi is not None else '?':>11}{('%.1f' % h) if h is not None else '?':>11}" for m, f, n, e, mi, h in b["rows"]]
    lines.append(f"total {b['gpu_hours']:.0f} GPU-hours = {b['wall_hours'] / 24:.1f} days on {gpus} GPUs over the rows with a timing (perfect packing); * add-on minutes are the repo's placeholders")
    if b["unknown"]:
        missing: dict[str, list[str]] = {}
        for item in b["unknown"]:
            model, _, rest = item.partition(" on ")
            missing.setdefault(model, []).append(rest.partition(" ")[0])
        lines.append("NOT INCLUDED (no measured timing): " + "; ".join(f"{m}: {', '.join(f)}" for m, f in missing.items()))
    return "\n".join(lines)
