"""Shared --train-fraction support: a seeded subset of the exported train split is written into the run directory and the trainer is pointed at it."""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

from baselines.export.record import sha256_file

SUBSET_DIR = "train_subset"
FRACTION_FILE = "train_fraction.json"
SUBSET_SALT = 0x7F4A


def check_fraction(fraction: float) -> float:
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"train fraction must lie in (0, 1], got {fraction!r}")
    return float(fraction)


def fraction_arg(text: str) -> float:
    try:
        return check_fraction(float(text))
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def add_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--train-fraction", type=fraction_arg, default=1.0,
                        help="train on a seeded random subset of this fraction of the exported train split (1.0 = all); validation and test never change")


def subset_size(n_train: int, fraction: float) -> int:
    # ceil(fraction * n) with the float product rounded first, so 0.1 * 30 gives 3 and not 4
    return min(n_train, max(1, math.ceil(round(fraction * n_train, 9)))) if n_train else 0


def subset_indices(n_train: int, fraction: float, seed: int) -> list[int]:
    """Sorted indices of the first ceil(fraction * n) entries of a permutation seeded by `seed`; nested across fractions for one seed."""
    check_fraction(fraction)
    order = np.random.default_rng([int(seed), SUBSET_SALT]).permutation(n_train)
    return sorted(int(i) for i in order[: subset_size(n_train, fraction)])


def write_subset_xyz(src: str, dst: str, indices: list[int], n_frames: int) -> int:
    """Copies the selected frames of an extxyz file text-for-text without parsing them; returns the number copied."""
    wanted, kept, i = set(indices), 0, 0
    tmp = f"{dst}.tmp"
    with open(src) as f, open(tmp, "w") as out:
        while True:
            count_line = f.readline()
            if not count_line.strip():
                break
            block = [count_line] + [f.readline() for _ in range(int(count_line) + 1)]
            if i in wanted:
                out.writelines(block)
                kept += 1
            i += 1
    if i != n_frames:
        os.remove(tmp)
        raise ValueError(f"{src} holds {i} frames but split.json says {n_frames}")
    os.replace(tmp, dst)
    return kept


def _link(target: str, link: str) -> None:
    if os.path.islink(link) or os.path.exists(link):
        os.remove(link)
    os.symlink(os.path.abspath(target), link)


def prepare_data_dir(data_dir: str, run_dir: str, fraction: float, seed: int) -> str:
    """Directory the trainer reads: `data_dir` itself at fraction 1, else <run_dir>/train_subset with a subset train.xyz and links to val, test."""
    if check_fraction(fraction) == 1.0:
        return data_dir
    with open(os.path.join(data_dir, "split.json")) as f:
        record = json.load(f)
    n_source = record["splits"]["train"]["n"]
    idx = subset_indices(n_source, fraction, seed)
    out = os.path.join(run_dir, SUBSET_DIR)
    os.makedirs(out, exist_ok=True)
    info = {"train_fraction": fraction, "seed": seed, "n_train": len(idx), "n_train_source": n_source}
    path = os.path.join(out, "train.xyz")
    done = os.path.join(out, "split.json")
    if os.path.exists(done) and os.path.exists(path) and json.load(open(done)).get("train_subset") == info:
        pass  # a pure function of (fraction, seed, n_source): a restarted run finds the identical file
    else:
        write_subset_xyz(os.path.join(data_dir, record["splits"]["train"]["file"]), path, idx, n_source)
        for name in ("val", "test"):
            _link(os.path.join(data_dir, record["splits"][name]["file"]), os.path.join(out, f"{name}.xyz"))
        record["splits"]["train"].update({"file": "train.xyz", "n": len(idx), "indices": f"subset fraction {fraction} seed {seed}", "sha256": sha256_file(path)})
        record["train_subset"] = info
        with open(f"{done}.tmp", "w") as f:
            json.dump(record, f, indent=1)
        os.replace(f"{done}.tmp", done)
    with open(os.path.join(run_dir, FRACTION_FILE), "w") as f:
        json.dump(info, f)
    return out


def record_fields(run_dir: str, fraction: float) -> dict:
    """Entries for wrapper.json: empty at fraction 1, so default runs write what they always wrote."""
    if fraction >= 1.0:
        return {}
    with open(os.path.join(run_dir, FRACTION_FILE)) as f:
        return json.load(f)
