"""Training loop for the 4G-HDNNP: energy, force and reference-charge losses, deterministic epoch order, checkpoint and exact resume."""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass

import torch

from baselines.provenance.seeding import capture_rng_state, restore_rng_state
from baselines.trainers.ckpt_guard import drop_unreadable

from .hdnnp4g import HDNNP4G
from .hdnnp4g_data import Frame, Targets, make_batch

CHECKPOINT = "checkpoint_latest.pt"
LOG = "train_log.jsonl"


@dataclass
class TrainConfig:
    epochs: int = 1
    batch_size: int = 8
    lr: float = 1e-3
    energy_weight: float = 1.0  # on mean squared per-atom energy error, eV^2
    forces_weight: float = 1.0  # on mean squared force component error, (eV/A)^2
    charge_weight: float = 1.0  # on mean squared reference-charge error, e^2
    charge_stage_epochs: int = 0  # leading epochs that fit only the charge network; it is frozen afterwards
    seed: int = 0


def epoch_order(n: int, seed: int, epoch: int) -> torch.Tensor:
    digest = int.from_bytes(hashlib.sha256(f"{seed}:{epoch}".encode()).digest()[:4], "little")
    return torch.randperm(n, generator=torch.Generator().manual_seed(digest))


def loss_terms(model: HDNNP4G, batch, tgt: Targets, need_forces: bool) -> dict[str, torch.Tensor]:
    pos = batch.positions.detach().requires_grad_(need_forces and tgt.forces is not None)
    parts = model.parts(batch.replace(positions=pos))
    energy = parts["e_elec"] + parts["e_short"]
    out = {"energy": (((energy - tgt.energy) / tgt.n_atoms) ** 2).mean()}
    if pos.requires_grad:
        (grad,) = torch.autograd.grad(energy.sum(), pos, create_graph=True)
        out["forces"] = ((-grad - tgt.forces) ** 2).mean()
    if tgt.charges is not None:
        out["charges"] = ((parts["q"] - tgt.charges) ** 2).mean()
    return out


def weighted(terms: dict[str, torch.Tensor], cfg: TrainConfig, charge_only: bool = False) -> torch.Tensor:
    w = {"energy": cfg.energy_weight, "forces": cfg.forces_weight, "charges": cfg.charge_weight}
    keys = ["charges"] if charge_only else list(terms)
    return sum(w[k] * terms[k] for k in keys if k in terms)


def set_charge_trainable(model: HDNNP4G, trainable: bool) -> None:
    for p in (*model.chi_net.parameters(), model.hardness_raw):
        p.requires_grad_(trainable)


def _save(path: str, payload: dict) -> None:
    torch.save(payload, path + ".tmp")
    os.replace(path + ".tmp", path)


@torch.no_grad()
def _validate(model, frames, cfg, dtype, device) -> float:
    total, n = torch.zeros((), dtype=torch.float64, device=device), 0
    for lo in range(0, len(frames), cfg.batch_size):
        chunk = frames[lo:lo + cfg.batch_size]
        batch, tgt = make_batch(chunk, dtype, device)
        with torch.enable_grad():
            terms = loss_terms(model, batch, tgt, need_forces=True)
        total += weighted(terms, cfg).detach().double() * len(chunk)
        n += len(chunk)
    return float(total) / max(n, 1)


def train(model: HDNNP4G, train_frames: list[Frame], val_frames: list[Frame], run_dir: str, cfg: TrainConfig, log=print) -> dict:
    """Runs epochs from the newest checkpoint to cfg.epochs; returns {'step', 'epoch', 'best_epoch'}."""
    os.makedirs(run_dir, exist_ok=True)
    if cfg.charge_stage_epochs and not all(f.charges is not None for f in train_frames):
        raise ValueError("charge_stage_epochs > 0 needs reference atomic charges in every training frame")
    dtype, device = next(model.parameters()).dtype, next(model.parameters()).device
    params = [p for p in model.parameters()]
    opt = torch.optim.Adam(params, lr=cfg.lr)
    ckpt_path = os.path.join(run_dir, CHECKPOINT)
    drop_unreadable(ckpt_path, log)
    start, step, best = 0, 0, {"score": float("inf"), "epoch": -1, "state": None}
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        restore_rng_state(ck["rng"])
        start, step, best = ck["epoch"] + 1, ck["step"], ck["best"]
        log(f"[hdnnp4g] resumed at epoch {start}, step {step}")
    n = len(train_frames)
    for epoch in range(start, cfg.epochs):
        stage1 = epoch < cfg.charge_stage_epochs
        set_charge_trainable(model, stage1 or cfg.charge_stage_epochs == 0)
        order = epoch_order(n, cfg.seed, epoch).tolist()
        t0, run = time.time(), torch.zeros((), dtype=torch.float64, device=device)
        for lo in range(0, n, cfg.batch_size):
            batch, tgt = make_batch([train_frames[i] for i in order[lo:lo + cfg.batch_size]], dtype, device)
            terms = loss_terms(model, batch, tgt, need_forces=not stage1)
            loss = weighted(terms, cfg, charge_only=stage1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            run += loss.detach().double() * len(order[lo:lo + cfg.batch_size])
        run = float(run)
        val = _validate(model, val_frames, cfg, dtype, device) if val_frames and not stage1 else None
        score = val if val is not None else run / n
        if not stage1 and score < best["score"]:
            best = {"score": score, "epoch": epoch, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        _save(ckpt_path, {"model": model.state_dict(), "optimizer": opt.state_dict(), "rng": capture_rng_state(), "epoch": epoch, "step": step,
                          "best": best, "train_config": asdict(cfg)})
        rec = {"epoch": epoch, "step": step, "train_loss": run / n, "val_loss": val, "seconds": round(time.time() - t0, 3)}
        with open(os.path.join(run_dir, LOG), "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"[hdnnp4g] {rec}")
    return {"step": step, "epoch": cfg.epochs - 1, "best_epoch": best["epoch"], "best_state": best["state"]}
