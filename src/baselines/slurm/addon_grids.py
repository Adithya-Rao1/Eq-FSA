"""One-at-a-time grid points for the add-on hyperparameters (the lr/energy grid of tuning.py covers learning rate); stdlib only."""
from __future__ import annotations

# kind -> (tag, flag, default, alternatives); defaults mirror LesConfig, RSAConfig and EwaldMPConfig (tests/test_addons_hparams.py compares them)
ADDON_AXES: dict[str, tuple[tuple[str, str, float, tuple[float, ...]], ...]] = {
    "les": (("sigma", "--les-sigma", 1.0, (0.5, 2.0)), ("dl", "--les-dl", 2.0, (1.0, 4.0))),
    "rsa": (("kcut", "--rsa-k-cutoff", 1.0, (0.5, 2.0)), ("hid", "--rsa-hidden", 32, (16, 64))),
    "ewald": (("nrbf", "--ewald-n-rbf", 16, (8, 32)), ("kcut", "--ewald-k-cutoff", 1.5, (1.0, 2.5)), ("nshells", "--ewald-n-shells", 32, (16, 64))),
}
BATCH_SIZE = {"mace": 32, "painn": 10}  # wrapper defaults
BATCH_FACTORS = (0.5, 2.0)  # full scope only
ADDON_MODELS = tuple(f"{base}_{kind}" for base in BATCH_SIZE for kind in ADDON_AXES)


def _tag(x: float) -> str:
    return f"{x:.3g}".replace("-", "m").replace("+", "").replace(".", "p")


def points(model: str, scope: str) -> list[tuple[str, dict]]:
    """[(tag, {flag: value})] varying one add-on hyperparameter (and, in the full scope, the batch size) away from the defaults."""
    if model not in ADDON_MODELS or scope == "none":
        return []
    base, _, kind = model.partition("_")
    out = []
    for tag, flag, default, alternatives in ADDON_AXES[kind]:
        for alt in alternatives:
            out.append((f"{tag}{_tag(alt)}", {flag: type(default)(alt)}))
    if scope == "full":
        out += [(f"bs{int(BATCH_SIZE[base] * f)}", {"--batch-size": int(BATCH_SIZE[base] * f)}) for f in BATCH_FACTORS]
    return out
