"""Caps the requested batch size at the number of train frames and records the effective value next to the run."""
from __future__ import annotations

import json
import os
import sys

BATCH_FILE = "batch_size.json"


def clamp_batch_size(kw: dict, default: int, data_dir: str, run_dir: str, write: bool = True) -> int:
    """Sets kw["batch_size"] to min(requested, n_train) (at least 1), writes <run_dir>/batch_size.json and returns the effective value."""
    requested = int(kw.get("batch_size") or default)
    try:
        with open(os.path.join(data_dir, "split.json")) as f:
            counts = {name: info["n"] for name, info in json.load(f)["splits"].items()}
    except FileNotFoundError:  # the trainer reports the missing export itself
        return requested
    effective = max(1, min(requested, counts["train"]))
    if effective != requested:
        print(f"[batch] requested batch size {requested} exceeds the {counts['train']} train frames; using {effective}", file=sys.stderr)
    if write:
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, BATCH_FILE), "w") as f:
            json.dump({"requested": requested, "effective": effective, "n_train": counts["train"], "n_val": counts["val"]}, f)
    kw["batch_size"] = effective
    return effective


def read_batch_size(run_dir: str) -> dict | None:
    path = os.path.join(run_dir, BATCH_FILE)
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)
