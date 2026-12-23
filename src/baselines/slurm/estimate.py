from __future__ import annotations

# Only minutes per epoch measured in the pilot are built in (validation and final evaluation included); other combinations are reported as unknown, not guessed. Stdlib only.

import argparse
from typing import Optional

EPOCH_MINUTES = {
    ("schnet", "qm9"): 10.0, ("painn", "qm9"): 8.9, ("mace", "qm9"): 36.0,
    ("schnet", "ani1x"): 10.5, ("painn", "ani1x"): 10.6, ("mace", "ani1x"): 29.0,
    ("schnet", "spice"): 2.0, ("painn", "spice"): 2.3, ("mace", "spice"): 17.0,
    ("mace", "md22"): 28.0,   # Ac-Ala3-NHMe: 39,554 validation frames per epoch uncapped dominate the cost
}
# PLACEHOLDERS until a timed run: add-on minutes per epoch = the measured base-model minutes times a guessed cost factor of the long-range term.
ADDON_COST_FACTOR = {"les": 1.3, "rsa": 1.6, "ewald": 1.5}
ADDON_MODELS = tuple(f"{base}_{kind}" for base in ("mace", "painn") for kind in ADDON_COST_FACTOR)
# PLACEHOLDERS until a timed run: standalone baselines (4G-HDNNP, LODE, LOREM) = guessed minutes per epoch per 1000 training frames times the provisional training-set size.
STANDALONE_MIN_PER_KFRAME = {"hdnnp4g": 1.0, "lode": 0.6, "lorem": 0.4}
STANDALONE_TRAIN_KFRAMES = {"qm9": 110.0, "rmd17": 0.95, "md22": 6.0, "ani1x": 100.0, "spice": 200.0}
STANDALONE_MODELS = tuple(STANDALONE_MIN_PER_KFRAME)
INSTANCES = {"qm9": 1, "rmd17": 10, "md22": 7, "ani1x": 1, "spice": 1}
MODELS = ("schnet", "painn", "nequip", "allegro", "mace", "equiformerv2")


def placeholder_timings(measured: dict[tuple[str, str], float]) -> dict[tuple[str, str], float]:
    out = {}
    for model in ADDON_MODELS:
        base, _, kind = model.partition("_")
        for (m, family), minutes in measured.items():
            if m == base:
                out[(model, family)] = minutes * ADDON_COST_FACTOR[kind]
    for model, per_kframe in STANDALONE_MIN_PER_KFRAME.items():
        for family, kframes in STANDALONE_TRAIN_KFRAMES.items():
            out[(model, family)] = per_kframe * kframes
    return out


def parse_pairs(items: list[str], cast) -> dict:
    out = {}
    for item in items or []:
        key, _, value = item.partition("=")
        out[key] = cast(value)
    return out


def estimate(epochs: dict[str, int], seeds: int, gpus: int, timings: dict[tuple[str, str], float], models=MODELS,
             instances: Optional[dict[str, int]] = None, extra_hours_per_run: float = 0.0) -> dict:
    instances = instances or INSTANCES
    rows, unknown, total = [], [], 0.0
    for model in models:
        for family, n_epochs in sorted(epochs.items()):
            minutes = timings.get((model, family))
            runs = instances[family] * seeds
            if minutes is None:
                unknown.append(f"{model} on {family} ({runs} runs)")
                continue
            hours = runs * (minutes * n_epochs / 60 + extra_hours_per_run)
            total += hours
            rows.append((model, family, runs, n_epochs, minutes, hours))
    return {"rows": rows, "unknown": unknown, "gpu_hours": total, "wall_hours": total / max(1, gpus)}


def render(result: dict, gpus: int) -> str:
    lines = [f"{'model':14}{'family':8}{'runs':>6}{'epochs':>8}{'min/epoch':>11}{'GPU-hours':>11}"]
    lines += [f"{m + ('*' if m in ADDON_MODELS + STANDALONE_MODELS else ''):14}{f:8}{r:>6}{e:>8}{mi:>11.1f}{h:>11.1f}" for m, f, r, e, mi, h in result["rows"]]
    if any(m in ADDON_MODELS for m, *_ in result["rows"]):
        lines.append("* add-on rows use placeholder timings (base model minutes times ADDON_COST_FACTOR), not measurements")
    if any(m in STANDALONE_MODELS for m, *_ in result["rows"]):
        lines.append("* standalone rows use guessed minutes per 1000 training frames (STANDALONE_MIN_PER_KFRAME), not measurements")
    lines.append(f"total {result['gpu_hours']:.0f} GPU-hours over the combinations with a timing = {result['wall_hours'] / 24:.1f} days on {gpus} GPUs "
                 f"(perfect packing; queue waits, evaluation and failed attempts are extra)")
    if result["unknown"]:
        lines.append(f"NOT INCLUDED (no measured timing): {', '.join(result['unknown'])}")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Estimate GPU-hours of the benchmark from measured minutes per epoch.")
    p.add_argument("--epochs", nargs="+", required=True, metavar="FAMILY=N", help="epochs per family, e.g. qm9=200 rmd17=500 md22=300 ani1x=50 spice=50")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--gpus", type=int, default=8)
    p.add_argument("--timing", nargs="*", default=[], metavar="MODEL:FAMILY=MIN", help="minutes per epoch, overriding/adding to the built-in pilot numbers")
    p.add_argument("--models", nargs="+", default=list(MODELS), help=f"add-ons ({', '.join(ADDON_MODELS)}) and standalone models ({', '.join(STANDALONE_MODELS)}) use placeholder timings")
    a = p.parse_args(argv)
    timings = {**placeholder_timings(EPOCH_MINUTES), **EPOCH_MINUTES}
    for key, value in parse_pairs(a.timing, float).items():
        model, _, family = key.partition(":")
        timings[(model, family)] = value
    epochs = parse_pairs(a.epochs, int)
    bad = set(epochs) - set(INSTANCES)
    if bad:
        p.error(f"unknown families {sorted(bad)}; expected {sorted(INSTANCES)}")
    print(render(estimate(epochs, a.seeds, a.gpus, timings, tuple(a.models)), a.gpus))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
