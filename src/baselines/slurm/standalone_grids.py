"""One-at-a-time grid points for the standalone baselines (4G-HDNNP, LODE, LOREM); the lr/energy grid of tuning.py covers learning rate. Stdlib only."""
from __future__ import annotations

# model -> ((tag, flag, default, ((suffix, value), ...)), ...); defaults mirror each wrapper's argparse defaults (tests/test_standalone_launch.py compares them)
AXES: dict[str, tuple[tuple[str, str, object, tuple[tuple[str, object], ...]], ...]] = {
    "hdnnp4g": (("rcut", "--r-cut", 5.0, (("4", 4.0), ("6", 6.0))), ("hid", "--hidden", "15,15", (("30x30", "30,30"), ("15x15x15", "15,15,15")))),
    "lode": (("smear", "--smearing", 1.0, (("0p5", 0.5), ("2", 2.0))), ("nrlr", "--n-radial-lr", 4, (("2", 2), ("6", 6))),
             ("rcut", "--r-cut", 5.0, (("4", 4.0), ("6", 6.0)))),
    "lorem": (("cut", "--cutoff", 5.0, (("4", 4.0), ("6", 6.0))), ("feat", "--num-features", 128, (("64", 64), ("256", 256)))),
}
BATCH_SIZE = {"hdnnp4g": 8, "lode": 16, "lorem": 8}  # wrapper defaults
BATCH_FACTORS = (0.5, 2.0)  # full scope only
MODELS = tuple(AXES)


def points(model: str, scope: str) -> list[tuple[str, dict]]:
    """[(tag, {flag: value})] varying one hyperparameter (and, in the full scope, the batch size) away from the wrapper defaults; epochs are not an axis."""
    if model not in AXES or scope == "none":
        return []
    out = [(f"{tag}{suffix}", {flag: value}) for tag, flag, _, alternatives in AXES[model] for suffix, value in alternatives]
    if scope == "full":
        out += [(f"bs{int(BATCH_SIZE[model] * f)}", {"--batch-size": int(BATCH_SIZE[model] * f)}) for f in BATCH_FACTORS]
    return out
