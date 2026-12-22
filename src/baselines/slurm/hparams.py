from __future__ import annotations

# <dir>/<model>.json and <dir>/<model>_<family>.json: {"epochs": N, "args": {"--lr": x}}; later directories override earlier ones key by key.

import json
import os
import shlex

DEFAULT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hparams")
_ALLOWED_TOP_KEYS = {"epochs", "args", "note"}


def _read(path: str) -> dict:
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    unknown = set(data) - _ALLOWED_TOP_KEYS
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}; allowed: {sorted(_ALLOWED_TOP_KEYS)}")
    args = data.get("args", {})
    if not isinstance(args, dict) or any(not str(k).startswith("--") for k in args):
        raise ValueError(f"{path}: 'args' must map CLI flags (starting with --) to values")
    if "--epochs" in args:
        raise ValueError(f"{path}: put the epoch count under the top-level 'epochs' key, not in 'args'")
    return data


def load_hparams(model: str, family: str, dirs: list[str]) -> dict:
    merged: dict = {"epochs": None, "args": {}}
    for directory in dirs:
        for name in (f"{model}.json", f"{model}_{family}.json"):
            path = os.path.join(directory, name)
            if not os.path.isfile(path):
                continue
            data = _read(path)
            if data.get("epochs") is not None:
                merged["epochs"] = int(data["epochs"])
            merged["args"].update(data.get("args", {}))
    return merged


def args_to_cli(args: dict) -> str:
    parts: list[str] = []
    for flag, value in args.items():
        if value is False or value is None:
            continue
        parts.append(flag)
        if value is not True:
            parts.append(shlex.quote(str(value)))
    return " ".join(parts)


def resolve(model: str, family: str, dirs: list[str], cli_epochs: int | None, cli_extra: str) -> tuple[int, str]:
    """Epochs: explicit --epochs > hparams file > 1. hparams flags come first so a user's --extra-adapter-args wins (argparse keeps the last)."""
    found = load_hparams(model, family, dirs)
    epochs = cli_epochs if cli_epochs is not None else (found["epochs"] if found["epochs"] is not None else 1)
    return epochs, " ".join(part for part in (args_to_cli(found["args"]), cli_extra) if part)
