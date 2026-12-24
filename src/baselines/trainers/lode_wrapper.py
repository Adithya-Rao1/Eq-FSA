"""Native trainer of the LODE baseline: Adam on energy and force loss over exported extxyz splits, checkpoint resume, shared evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from baselines.contract.batch import Batch, collate, energy_and_forces
from baselines.export.extxyz import CHARGE_KEY, ENERGY_KEY, FORCES_KEY, frame_charge, read_extxyz
from baselines.longrange.standalone.lode import LodeConfig, LodeModel
from baselines.longrange.standalone.lode_basis import RadialConfig
from baselines.longrange.standalone.lode_lr import LongRangeConfig
from baselines.longrange.standalone.lode_sr import ShortRangeConfig
from baselines.trainers import train_fraction as tf
from baselines.trainers.batch_clamp import clamp_batch_size
from baselines.trainers.ckpt_guard import drop_unreadable

TRAIN_DONE = "TRAIN_DONE"
MODEL_FILE = "lode.pt"
STATS_FRAMES = 2000  # frames used for feature standardization


def checkpoint_path(run_dir: str) -> str:
    return os.path.join(run_dir, "checkpoints", "last.pt")


def model_path(run_dir: str) -> str:
    return os.path.join(run_dir, MODEL_FILE)


def load_split(data_dir: str, name: str) -> list[dict]:
    """Frames of one exported split as dicts of numpy arrays; forces are None when any frame lacks them."""
    atoms = read_extxyz(os.path.join(data_dir, f"{name}.xyz")) if os.path.getsize(os.path.join(data_dir, f"{name}.xyz")) else []
    return [
        {"positions": a.get_positions(), "atomic_numbers": a.get_atomic_numbers(), "cell": a.cell.array.T, "pbc": a.pbc, "charge": frame_charge(a),
         "energy": float(a.info[ENERGY_KEY]), "forces": np.asarray(a.arrays[FORCES_KEY]) if FORCES_KEY in a.arrays else None}
        for a in atoms
    ]


def make_batch(frames: list[dict], idx, dtype: torch.dtype, device: str) -> tuple[Batch, torch.Tensor, torch.Tensor | None]:
    sel = [frames[i] for i in idx]
    b = collate(sel, dtype)
    b = b.replace(**{k: v.to(device) for k, v in b.__dict__.items()})
    energy = torch.tensor([f["energy"] for f in sel], dtype=dtype, device=device)
    forces = None if any(f["forces"] is None for f in sel) else torch.tensor(np.concatenate([f["forces"] for f in sel]), dtype=dtype, device=device)
    return b, energy, forces


def epoch_order(n: int, seed: int, epoch: int) -> np.ndarray:
    """Shuffle that depends only on (seed, epoch), so a resumed run sees the order an uninterrupted run would."""
    digest = hashlib.sha256(f"{seed}:{epoch}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little")).permutation(n)


def loss_terms(model: LodeModel, batch: Batch, e_ref, f_ref, train: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    n_atoms = torch.bincount(batch.graph_index, minlength=batch.num_graphs).to(e_ref.dtype)
    if f_ref is None:
        energy = model.energy(batch)
        return (((energy - e_ref) / n_atoms) ** 2).mean(), None
    leaf = batch.replace(positions=batch.positions.detach().clone().requires_grad_(True)) if train else batch
    out = energy_and_forces(model.energy, leaf)
    return (((out.energy - e_ref) / n_atoms) ** 2).mean(), ((out.forces - f_ref) ** 2).mean()


def total_loss(terms, energy_weight: float, forces_weight: float):
    return energy_weight * terms[0] + (forces_weight * terms[1] if terms[1] is not None else 0.0)


def validation_loss(model, frames, args, dtype, device) -> float:
    model.eval()
    total, count = 0.0, 0
    for lo in range(0, len(frames), args.batch_size):
        idx = range(lo, min(lo + args.batch_size, len(frames)))
        b, e, f = make_batch(frames, idx, dtype, device)
        total += float(total_loss(loss_terms(model, b, e, f, False), args.energy_weight, args.forces_weight).detach()) * len(idx)
        count += len(idx)
    model.train()
    return total / count


def train_epoch(model, opt, frames, args, epoch: int, dtype, device) -> int:
    steps = 0
    order = epoch_order(len(frames), args.seed, epoch)
    for lo in range(0, len(order), args.batch_size):
        b, e, f = make_batch(frames, order[lo : lo + args.batch_size], dtype, device)
        opt.zero_grad()
        total_loss(loss_terms(model, b, e, f, True), args.energy_weight, args.forces_weight).backward()
        opt.step()
        steps += 1
    return steps


def save_atomic(obj: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def config_from_args(a: argparse.Namespace, species: list[int]) -> LodeConfig:
    return LodeConfig(
        species=tuple(species), sr=ShortRangeConfig(r_cut=a.r_cut, n_radial=a.n_radial_sr, l_max=a.l_max), lr=LongRangeConfig(smearing=a.smearing),
        radial=RadialConfig(n_radial=a.n_radial_lr, radius=a.lr_radius), hidden=tuple(a.hidden), use_sr=not a.no_sr, use_lr=not a.no_lr,
        lr_backend="torch", dtype=a.dtype, seed=a.seed,
    )


def run(a: argparse.Namespace) -> int:
    marker = os.path.join(a.run_dir, TRAIN_DONE)
    if os.path.exists(marker):
        print(f"[lode] {marker} exists; nothing to do")
        return 0
    os.makedirs(a.run_dir, exist_ok=True)
    with open(os.path.join(a.data_dir, "split.json")) as f:
        record = json.load(f)
    dtype, device = getattr(torch, a.dtype), a.device
    train_dir = tf.prepare_data_dir(a.data_dir, a.run_dir, a.train_fraction, a.seed)
    a.batch_size = clamp_batch_size({"batch_size": a.batch_size}, 16, train_dir, a.run_dir, write=not a.dry_run)
    train, val = load_split(train_dir, "train"), load_split(train_dir, "val")
    cfg = config_from_args(a, record["atomic_numbers"])
    model = LodeModel(cfg).to(device)
    print(f"[lode] {len(train)} train / {len(val)} val frames, {model.n_features} features, {sum(p.numel() for p in model.parameters())} head parameters")
    if a.dry_run:
        return 0
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    drop_unreadable(checkpoint_path(a.run_dir))
    start, step, best, best_state = 0, 0, float("inf"), None
    if os.path.exists(checkpoint_path(a.run_dir)):
        ck = torch.load(checkpoint_path(a.run_dir), map_location=device, weights_only=True)
        if ck["config"] != cfg.to_dict():
            raise ValueError("checkpoint was written with a different model configuration; use a new run directory")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start, step, best, best_state = ck["epoch"], ck["step"], ck["best"], ck["best_state"]
        print(f"[lode] resuming at epoch {start}, step {step}")
    else:
        stats_idx = epoch_order(len(train), a.seed, -1)[:STATS_FRAMES]
        model.fit_feature_statistics([make_batch(train, stats_idx[lo : lo + a.batch_size], dtype, device)[0] for lo in range(0, len(stats_idx), a.batch_size)])
        chunks = [make_batch(train, range(lo, min(lo + a.batch_size, len(train))), dtype, device) for lo in range(0, len(train), a.batch_size)]
        model.fit_references([c[0] for c in chunks], [c[1] for c in chunks])
    t0 = time.time()
    for epoch in range(start, a.epochs):
        step += train_epoch(model, opt, train, a, epoch, dtype, device)
        score = validation_loss(model, val, a, dtype, device) if val else float("nan")
        if val and score < best:
            best, best_state = score, {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"[lode] epoch {epoch + 1}/{a.epochs} step {step} val loss {score:.4e} ({time.time() - t0:.0f} s)")
        save_atomic({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch + 1, "step": step, "best": best, "best_state": best_state,
                     "config": cfg.to_dict()}, checkpoint_path(a.run_dir))
    save_atomic({"config": cfg.to_dict(), "state": best_state if best_state is not None else model.state_dict()}, model_path(a.run_dir))
    open(marker, "w").close()
    if not a.skip_eval:
        result = evaluate(a.data_dir, a.run_dir, os.path.join(a.run_dir, "metrics.json"), device, a.seed)
        print(json.dumps({k: v for k, v in result.items() if k in ("val", "test")}, indent=1)[:2000])
    return 0


def load_model(run_dir: str, device: str = "cpu") -> LodeModel:
    ck = torch.load(model_path(run_dir), map_location=device, weights_only=True)
    model = LodeModel(LodeConfig.from_dict(ck["config"]))
    model.load_state_dict(ck["state"])
    return model.to(device).eval()


def load_calculator(run_dir: str, device: str = "cpu"):
    from ase.calculators.calculator import Calculator, all_changes

    model = load_model(run_dir, device)
    dtype = next(model.parameters()).dtype

    class LodeCalculator(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            frame = {"positions": atoms.get_positions(), "atomic_numbers": atoms.get_atomic_numbers(), "cell": atoms.cell.array.T, "pbc": atoms.pbc,
                     "charge": float(atoms.info.get(CHARGE_KEY, 0.0))}
            b = collate([frame], dtype)
            out = model(b.replace(**{k: v.to(device) for k, v in b.__dict__.items()}))
            self.results = {"energy": float(out.energy[0]), "forces": out.forces.detach().cpu().numpy().astype(np.float64)}

    return LodeCalculator()


def evaluate(data_dir: str, run_dir: str, out_path: str, device: str, seed: int | None) -> dict:
    from baselines.evaluation import run_eval

    original = run_eval.build_calculator
    run_eval.build_calculator = lambda model, record, run, dev: load_calculator(run, dev)  # evaluate_run resolves the calculator through this attribute
    try:
        return run_eval.evaluate_run("lode", data_dir, run_dir, device, seed, out_path)
    finally:
        run_eval.build_calculator = original


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train the LODE baseline (short-range power spectrum + Coulomb potential-field coefficients, MLP head) on exported extxyz splits.")
    p.add_argument("--data-dir", required=True, help="directory written by the exporters")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    p.add_argument("--epochs", type=int, default=1, help="passes over the training set (Adam; no closed-form fit)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--energy-weight", type=float, default=10.0, help="weight of the per-atom energy MSE (eV^2/atom^2)")
    p.add_argument("--forces-weight", type=float, default=1.0, help="weight of the force MSE (eV^2/A^2)")
    p.add_argument("--r-cut", type=float, default=5.0)
    p.add_argument("--n-radial-sr", type=int, default=6)
    p.add_argument("--l-max", type=int, default=3)
    p.add_argument("--smearing", type=float, default=1.0, help="Gaussian width of the charge density in the potential field (A)")
    p.add_argument("--lr-radius", type=float, default=4.0, help="radius parameter of the radial basis of the potential-field expansion (A)")
    p.add_argument("--n-radial-lr", type=int, default=4)
    p.add_argument("--hidden", type=int, nargs="*", default=[64, 64], help="MLP widths; none gives a linear head")
    p.add_argument("--no-sr", action="store_true", help="long-range features only")
    p.add_argument("--no-lr", action="store_true", help="short-range features only")
    tf.add_argument(p)
    p.add_argument("--skip-eval", action="store_true", help="train only; metrics.json is then written by the evaluation step")
    p.add_argument("--dry-run", action="store_true", help="read the data, build the model, print sizes, do not train")
    return p


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
