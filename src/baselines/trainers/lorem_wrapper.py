from __future__ import annotations

# metatrain 2026.5 `experimental.lorem`:
#  - the model takes only species, positions, cell and pbc (no total-charge input); periodic systems use Ewald with a neutralizing background, non-periodic ones a direct 1/r sum over all pairs;
#  - `mtt train` writes checkpoints to <cwd>/outputs/<date>/<time>/model_<epoch>.ckpt every `checkpoint_interval` epochs with optimizer, scheduler and epoch, and `--restart <ckpt>` restores them;
#  - the exported TorchScript model is <cwd>/model.pt; the final evaluation of `mtt train` is switched off, the shared evaluator scores it.

import argparse
import glob
import json
import os
import subprocess
import sys

import yaml

from baselines.export.extxyz import ENERGY_KEY, FORCES_KEY
from baselines.trainers import train_fraction as tf
from baselines.trainers.ckpt_guard import drop_unreadable

ARCHITECTURE = "experimental.lorem"
TRAIN_DONE = "TRAIN_DONE"
MODEL_FILE = "model.pt"
OPTIONS_FILE = "options.yaml"
DEVICES = ("cpu", "cuda")
PRECISIONS = (32, 64)
PINNED_PACKAGES = ("metatrain", "metatomic-torch", "metatensor-torch", "torch-pme", "vesin", "torch")


def final_model_path(run_dir: str) -> str:
    return os.path.join(run_dir, MODEL_FILE)


def newest_checkpoint(run_dir: str) -> str | None:
    # model_<epoch>.ckpt only: the final model.ckpt copy is written after training ends, and a half-written file is set aside first
    drop_unreadable(os.path.join(run_dir, "outputs", "*", "*", "model_*.ckpt"))
    found = glob.glob(os.path.join(run_dir, "outputs", "*", "*", "model_*.ckpt"))
    return max(found, key=os.path.getmtime) if found else None


def _dataset(path: str, has_forces: bool) -> dict:
    target = {"key": ENERGY_KEY, "unit": "eV", "quantity": "energy"}
    if has_forces:
        target["forces"] = {"key": FORCES_KEY}
    return {"systems": {"read_from": path, "length_unit": "angstrom"}, "targets": {"energy": target}}


def build_options(
    data_dir: str, seed: int, *, device: str = "cuda", epochs: int = 1, batch_size: int = 8, lr: float = 1e-3, cutoff: float = 5.0, max_degree: int = 6,
    max_degree_lr: int = 2, num_features: int = 128, num_spherical_features: int = 8, num_radial: int = 32, num_message_passing: int = 0,
    energy_weight: float = 0.5, forces_weight: float = 0.5, precision: int = 32, checkpoint_interval: int = 1, has_forces: bool = True,
    overrides: dict | None = None,
) -> dict:
    if device not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    energy_loss = {"type": "mse", "weight": energy_weight}
    if has_forces:
        energy_loss["gradients"] = {"positions": {"type": "mse", "weight": forces_weight}}
    opts = {
        "architecture": {
            "name": ARCHITECTURE,
            "model": {"cutoff": cutoff, "max_degree": max_degree, "max_degree_lr": max_degree_lr, "num_features": num_features,
                      "num_spherical_features": num_spherical_features, "num_radial": num_radial, "num_message_passing": num_message_passing},
            "training": {"batch_size": batch_size, "num_epochs": epochs, "learning_rate": lr, "checkpoint_interval": checkpoint_interval,
                         "loss": {"energy": energy_loss}},
        },
        "device": device, "base_precision": precision, "seed": seed, "final_eval": False,
        "training_set": _dataset(os.path.join(os.path.abspath(data_dir), "train.xyz"), has_forces),
        "validation_set": _dataset(os.path.join(os.path.abspath(data_dir), "val.xyz"), has_forces),
    }
    for dotted, value in (overrides or {}).items():
        node = opts
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return opts


def write_options(opts: dict, run_dir: str) -> str:
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(os.path.abspath(run_dir), OPTIONS_FILE)
    with open(path, "w") as f:
        yaml.safe_dump(opts, f, sort_keys=False)
    return path


def build_command(options_path: str, restart: str | None = None) -> list[str]:
    cmd = [sys.executable, "-m", "metatrain", "train", options_path, "-o", MODEL_FILE]
    return cmd + ["--restart", restart] if restart else cmd


def package_versions() -> dict:
    from importlib import metadata

    out = {}
    for name in PINNED_PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def split_has_forces(data_dir: str) -> bool:
    with open(os.path.join(data_dir, "split.json")) as f:
        rec = json.load(f)
    return all(rec["splits"][name]["has_forces"] for name in ("train", "val") if rec["splits"][name]["n"])


def run(data_dir: str, run_dir: str, seed: int, dry_run: bool = False, train_fraction: float = 1.0, **kw) -> int:
    marker = os.path.join(run_dir, TRAIN_DONE)
    if os.path.exists(marker):
        print(f"[lorem] {marker} exists; nothing to do")
        return 0
    data_dir = tf.prepare_data_dir(data_dir, run_dir, train_fraction, seed)
    kw.setdefault("has_forces", split_has_forces(data_dir))
    opts_path = write_options(build_options(data_dir, seed, **kw), run_dir)
    with open(os.path.join(run_dir, "wrapper.json"), "w") as f:
        json.dump({"model": "lorem", "architecture": ARCHITECTURE, "versions": package_versions(), "seed": seed, **tf.record_fields(run_dir, train_fraction)}, f)
    restart = newest_checkpoint(run_dir)
    cmd = build_command(opts_path, restart)
    print("[lorem] " + " ".join(cmd))
    if dry_run:
        return 0
    rc = subprocess.call(cmd, cwd=run_dir)
    if rc == 0 and os.path.exists(final_model_path(run_dir)):
        open(marker, "w").close()
    return rc


def load_calculator(run_dir: str, device: str = "cpu"):
    from metatomic_ase import MetatomicCalculator

    try:  # registers the installed sphericart ops; loading the exported copy as well would register them twice and abort the process
        import sphericart.torch  # noqa: F401

        extensions = None
    except ImportError:
        extensions = os.path.join(run_dir, "extensions")
    return MetatomicCalculator(final_model_path(run_dir), device=device, extensions_directory=extensions, check_consistency=False)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train LOREM with metatrain's native trainer on exported extxyz splits.")
    p.add_argument("--data-dir", required=True, help="directory written by export/export_splits.py")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda", choices=DEVICES)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--cutoff", type=float, default=5.0)
    p.add_argument("--max-degree", type=int, default=6)
    p.add_argument("--max-degree-lr", type=int, default=2)
    p.add_argument("--num-features", type=int, default=128)
    p.add_argument("--num-spherical-features", type=int, default=8)
    p.add_argument("--num-radial", type=int, default=32)
    p.add_argument("--num-message-passing", type=int, default=0, help="extra short-range steps after the initial density; the paper uses 0")
    p.add_argument("--energy-weight", type=float, default=0.5)
    p.add_argument("--forces-weight", type=float, default=0.5)
    p.add_argument("--precision", type=int, default=32, choices=PRECISIONS)
    p.add_argument("--checkpoint-interval", type=int, default=1, help="epochs between restart checkpoints")
    tf.add_argument(p)
    p.add_argument("--dry-run", action="store_true", help="write the options file, print the command, do not train")
    return p


def main(argv: list[str] | None = None) -> int:
    a = vars(build_parser().parse_args(argv))
    data_dir, run_dir, seed, dry = a.pop("data_dir"), a.pop("run_dir"), a.pop("seed"), a.pop("dry_run")
    return run(data_dir, run_dir, seed, dry, **a)


if __name__ == "__main__":
    raise SystemExit(main())
