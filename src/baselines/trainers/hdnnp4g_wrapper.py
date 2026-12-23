from __future__ import annotations

# Native trainer for the 4G-HDNNP (Ko et al. 2021): torch implementation under longrange/standalone, trained with Adam on energies, forces and optional
# reference atomic charges; resumes from checkpoint_latest.pt (model, optimizer, step) and writes model.pt, TRAIN_DONE and metrics.json.

import argparse
import json
import os
import time

import torch

from baselines.longrange.standalone.hdnnp4g import build_hdnnp4g
from baselines.longrange.standalone.hdnnp4g_calc import load_model, make_calculator, save_model
from baselines.longrange.standalone.hdnnp4g_config import HDNNP4GConfig
from baselines.longrange.standalone.hdnnp4g_data import CHARGES_KEY, composition_counts, load_frames, make_batch
from baselines.longrange.standalone.hdnnp4g_descriptors import SymmetryConfig
from baselines.longrange.standalone.hdnnp4g_train import TrainConfig, train
from baselines.provenance.seeding import set_seed
from baselines.trainers import train_fraction as tf

TRAIN_DONE = "TRAIN_DONE"
MODEL_FILE = "model.pt"
MODEL_NAME = "hdnnp4g"
EVAL_SPLITS = ("val", "test")


def model_path(run_dir: str) -> str:
    return os.path.join(run_dir, MODEL_FILE)


def resolve_configs(record: dict, a: argparse.Namespace) -> tuple[HDNNP4GConfig, TrainConfig]:
    cfg = HDNNP4GConfig(
        species=tuple(record["atomic_numbers"]), symmetry=SymmetryConfig(r_cut=a.r_cut), hidden=tuple(int(h) for h in a.hidden.split(",")),
        ewald_eps=a.ewald_eps, ewald_r_cut=a.ewald_r_cut,
    )
    tcfg = TrainConfig(
        epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, energy_weight=a.energy_weight, forces_weight=a.forces_weight,
        charge_weight=a.charge_weight, charge_stage_epochs=a.charge_stage_epochs, seed=a.seed,
    )
    return cfg, tcfg


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"--device {device} requested but CUDA is not available")
    return device


def initialize(model, frames, chunk: int = 64) -> None:
    dtype, device = next(model.parameters()).dtype, next(model.parameters()).device
    feats, zs = [], []
    with torch.no_grad():
        for lo in range(0, len(frames), chunk):
            batch, _ = make_batch(frames[lo:lo + chunk], dtype, device)
            feats.append(model.raw_features(batch))
            zs.append(batch.atomic_numbers)
    model.fit_scaling(torch.cat(feats), torch.cat(zs))
    _, tgt = make_batch(frames, dtype)
    model.fit_reference_energies(composition_counts(frames, model.cfg.species), tgt.energy)


def evaluate(run_dir: str, data_dir: str, out_path: str, device: str, seed: int, config: dict) -> dict:
    from baselines.evaluation.evaluate import evaluate_file
    from baselines.evaluation.run_eval import provenance_block, read_train_time, run_environment

    with open(os.path.join(data_dir, "split.json")) as f:
        record = json.load(f)
    calc = load_calculator(run_dir, device)
    result: dict = {"model": MODEL_NAME, "dataset": record["dataset"], "split": record["split"], "seed": seed, "export_dir": data_dir}
    t0 = time.time()
    for name in EVAL_SPLITS:
        info = record["splits"][name]
        result[name] = evaluate_file(calc, os.path.join(data_dir, info["file"])) if info["n"] else None
    result["eval_time_s"] = round(time.time() - t0, 1)
    result["environment"] = run_environment(device)
    result.update(read_train_time(run_dir) or {})
    result["provenance"] = provenance_block(data_dir, record, config)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path + ".tmp", "w") as f:
        json.dump(result, f, indent=1)
    os.replace(out_path + ".tmp", out_path)
    return result


def load_calculator(run_dir: str, device: str = "cpu"):
    with open(os.path.join(run_dir, "wrapper.json")) as f:
        meta = json.load(f)
    return make_calculator(load_model(model_path(run_dir), device), meta["charge_key"])


def run(a: argparse.Namespace) -> int:
    a.device = resolve_device(a.device)
    with open(os.path.join(a.data_dir, "split.json")) as f:
        record = json.load(f)
    cfg, tcfg = resolve_configs(record, a)
    charge_key = CHARGES_KEY if a.charge_key == "default" else a.charge_key
    train_dir = tf.prepare_data_dir(a.data_dir, a.run_dir, a.train_fraction, a.seed)
    summary = {"model": MODEL_NAME, "config": cfg.to_dict(), "train": tcfg.__dict__, "charge_key": charge_key, **tf.record_fields(a.run_dir, a.train_fraction)}
    if a.dry_run:
        print(json.dumps(summary, indent=1))
        return 0
    os.makedirs(a.run_dir, exist_ok=True)
    marker = os.path.join(a.run_dir, TRAIN_DONE)
    if os.path.exists(marker):
        print(f"[{MODEL_NAME}] {marker} exists; nothing to train")
    else:
        t0, ok = time.time(), False
        try:
            set_seed(a.seed, deterministic=False)
            with open(os.path.join(train_dir, "split.json")) as f:
                train_record = json.load(f)
            frames = {s: load_frames(os.path.join(train_dir, train_record["splits"][s]["file"]), charge_key) if train_record["splits"][s]["n"] else []
                      for s in ("train", "val")}
            model = build_hdnnp4g(cfg).to(a.device)
            initialize(model, frames["train"])
            out = train(model, frames["train"], frames["val"], a.run_dir, tcfg)
            if out["best_state"] is not None:
                model.load_state_dict(out["best_state"])
            save_model(model_path(a.run_dir), model, {"best_epoch": out["best_epoch"], "step": out["step"]})
            with open(os.path.join(a.run_dir, "wrapper.json"), "w") as f:
                json.dump(summary, f)
            open(marker, "w").close()
            ok = True
        finally:
            with open(os.path.join(a.run_dir, "train_time.jsonl"), "a") as f:
                f.write(json.dumps({"seconds": round(time.time() - t0, 1), "ok": ok}) + "\n")
    if not a.skip_eval:
        evaluate(a.run_dir, a.data_dir, a.metrics_out or os.path.join(a.run_dir, "metrics.json"), a.device, a.seed, summary)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train the 4G-HDNNP on exported extxyz splits (cell, pbc, total charge, optional per-atom charges).")
    p.add_argument("--data-dir", required=True, help="directory written by export/export_splits.py")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu", help="auto picks cuda when available; cpu stays the default")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--r-cut", type=float, default=5.0, help="symmetry-function cutoff in A")
    p.add_argument("--hidden", default="15,15", help="hidden layer sizes of the atomic networks, comma separated")
    p.add_argument("--energy-weight", type=float, default=1.0)
    p.add_argument("--forces-weight", type=float, default=1.0)
    p.add_argument("--charge-weight", type=float, default=1.0)
    p.add_argument("--charge-stage-epochs", type=int, default=0, help="leading epochs that fit only the charge network on reference charges (then frozen)")
    p.add_argument("--charge-key", default="default", help="extxyz per-atom array holding reference charges (default REF_charges; absent array = no charge loss)")
    p.add_argument("--ewald-eps", type=float, default=1e-8)
    p.add_argument("--ewald-r-cut", type=float, default=None)
    tf.add_argument(p)
    p.add_argument("--metrics-out", default=None)
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print the resolved configuration and exit")
    return p


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
