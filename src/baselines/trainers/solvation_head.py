"""Library-free core of the E4 solvation heads: pooling, readout MLP, loss, metrics, resumable trainer and the shared CLI."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os

import numpy as np
import torch
from torch import nn

from baselines.config.units import kcal_per_mol_to_ev

MEV_PER_EV = 1000.0
CKPT_NAME = "solvation_ckpt.pt"
POOLS = ("mean", "sum", "mean_sum")
LOSSES = ("mse", "huber")


@dataclasses.dataclass(frozen=True)
class HeadConfig:
    hidden_dim: int = 128
    pool: str = "mean_sum"


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    lr: float = 1e-3
    backbone_lr_mult: float = 0.1
    freeze_backbone: bool = False
    weight_decay: float = 0.0
    batch_size: int = 16
    max_steps: int = 1000
    ckpt_every: int = 100
    log_every: int = 50
    grad_clip: float = 10.0
    loss: str = "mse"
    huber_delta: float = 1.0
    seed: int = 0


@dataclasses.dataclass
class AtomBatch:
    z: torch.Tensor
    pos: torch.Tensor
    batch: torch.Tensor
    n_graphs: int

    def to(self, device) -> "AtomBatch":
        return AtomBatch(self.z.to(device), self.pos.to(device), self.batch.to(device), self.n_graphs)


@dataclasses.dataclass
class Example:
    solute_z: torch.Tensor
    solute_pos: torch.Tensor
    solvent_z: torch.Tensor
    solvent_pos: torch.Tensor
    target: float


def collate_atoms(zs: list[torch.Tensor], poss: list[torch.Tensor]) -> AtomBatch:
    batch = torch.repeat_interleave(torch.arange(len(zs)), torch.tensor([len(z) for z in zs]))
    return AtomBatch(torch.cat(zs), torch.cat(poss), batch, len(zs))


def collate_examples(examples: list[Example]) -> tuple[AtomBatch, AtomBatch, torch.Tensor]:
    solute = collate_atoms([e.solute_z for e in examples], [e.solute_pos for e in examples])
    solvent = collate_atoms([e.solvent_z for e in examples], [e.solvent_pos for e in examples])
    return solute, solvent, torch.tensor([e.target for e in examples], dtype=torch.get_default_dtype())


def radius_edges(pos: torch.Tensor, batch: torch.Tensor, r_max: float) -> torch.Tensor:
    # Directed pairs i != j of the same graph closer than r_max, shape [2, n_edges] as (sender, receiver).
    d = torch.cdist(pos, pos)
    mask = (d < r_max) & (batch[:, None] == batch[None, :]) & ~torch.eye(len(pos), dtype=torch.bool, device=pos.device)
    return mask.nonzero().T.contiguous()


def pool_atoms(feats: torch.Tensor, batch: torch.Tensor, n_graphs: int, mode: str) -> torch.Tensor:
    total = feats.new_zeros(n_graphs, feats.shape[-1]).index_add_(0, batch, feats)
    mean = total / torch.bincount(batch, minlength=n_graphs).clamp(min=1).unsqueeze(-1).to(feats.dtype)
    return {"mean": mean, "sum": total, "mean_sum": torch.cat([mean, total], dim=-1)}[mode]


class SolvationHead(nn.Module):
    # extractor: nn.Module with attribute out_dim and forward(AtomBatch) -> [n_atoms, out_dim] rotation-invariant features.
    def __init__(self, extractor: nn.Module, cfg: HeadConfig = HeadConfig()):
        super().__init__()
        if cfg.pool not in POOLS:
            raise ValueError(f"unknown pool {cfg.pool!r}; expected one of {POOLS}")
        self.cfg = cfg
        self.extractor = extractor
        width = 2 * extractor.out_dim * (2 if cfg.pool == "mean_sum" else 1)
        self.readout = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, cfg.hidden_dim), nn.SiLU(), nn.Linear(cfg.hidden_dim, cfg.hidden_dim), nn.SiLU(), nn.Linear(cfg.hidden_dim, 1),
        )
        self.register_buffer("target_mean", torch.zeros(()))
        self.register_buffer("target_std", torch.ones(()))

    def set_target_stats(self, targets: torch.Tensor) -> None:
        self.target_mean.copy_(targets.mean())
        self.target_std.copy_(targets.std(unbiased=False).clamp(min=1e-6) if len(targets) > 1 else torch.ones(()))

    def describe(self, atoms: AtomBatch) -> torch.Tensor:
        return pool_atoms(self.extractor(atoms), atoms.batch, atoms.n_graphs, self.cfg.pool)

    def forward(self, solute: AtomBatch, solvent: AtomBatch) -> torch.Tensor:
        h = torch.cat([self.describe(solute), self.describe(solvent)], dim=-1)
        return self.target_mean + self.target_std * self.readout(h).squeeze(-1)


def scalar_loss(pred: torch.Tensor, target: torch.Tensor, kind: str, delta: float) -> torch.Tensor:
    if kind == "mse":
        return nn.functional.mse_loss(pred, target)
    if kind == "huber":
        return nn.functional.huber_loss(pred, target, delta=delta)
    raise ValueError(f"unknown loss {kind!r}; expected one of {LOSSES}")


def regression_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    err = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    mae, rmse = float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err ** 2)))
    return {
        "n_structures": int(err.size), "mae_kcal_per_mol": mae, "rmse_kcal_per_mol": rmse,
        "mae_meV": float(kcal_per_mol_to_ev(mae) * MEV_PER_EV), "rmse_meV": float(kcal_per_mol_to_ev(rmse) * MEV_PER_EV),
    }


def epoch_order(n: int, seed: int, epoch: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(int(np.random.SeedSequence([seed, epoch]).generate_state(1)[0]))
    return torch.randperm(n, generator=gen)


class Trainer:
    def __init__(self, head: SolvationHead, cfg: TrainConfig, run_dir: str, train: list[Example], device: str = "cpu"):
        if cfg.loss not in LOSSES:
            raise ValueError(f"unknown loss {cfg.loss!r}; expected one of {LOSSES}")
        self.head, self.cfg, self.run_dir, self.train, self.device = head.to(device), cfg, run_dir, train, device
        self.step = 0
        head.extractor.requires_grad_(not cfg.freeze_backbone)
        groups = [{"params": list(head.readout.parameters()), "lr": cfg.lr}]
        if not cfg.freeze_backbone:
            groups.append({"params": list(head.extractor.parameters()), "lr": cfg.lr * cfg.backbone_lr_mult})
        self.opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
        self.steps_per_epoch = math.ceil(len(train) / cfg.batch_size)

    @property
    def ckpt_path(self) -> str:
        return os.path.join(self.run_dir, CKPT_NAME)

    def save(self) -> None:
        os.makedirs(self.run_dir, exist_ok=True)
        tmp = self.ckpt_path + ".tmp"
        torch.save({"step": self.step, "model": self.head.state_dict(), "optimizer": self.opt.state_dict()}, tmp)
        os.replace(tmp, self.ckpt_path)

    def resume(self) -> bool:
        if not os.path.exists(self.ckpt_path):
            return False
        ck = torch.load(self.ckpt_path, map_location=self.device)
        self.head.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["optimizer"])
        self.step = int(ck["step"])
        return True

    def batch_at(self, step: int) -> list[Example]:
        epoch, k = divmod(step, self.steps_per_epoch)
        idx = epoch_order(len(self.train), self.cfg.seed, epoch)[k * self.cfg.batch_size:(k + 1) * self.cfg.batch_size]
        return [self.train[i] for i in idx.tolist()]

    def fit(self, on_step=None) -> list[float]:
        cfg, losses = self.cfg, []
        self.head.train()
        if cfg.freeze_backbone:
            self.head.extractor.eval()
        while self.step < cfg.max_steps:
            solute, solvent, y = collate_examples(self.batch_at(self.step))
            pred = self.head(solute.to(self.device), solvent.to(self.device))
            loss = scalar_loss(pred, y.to(self.device), cfg.loss, cfg.huber_delta)
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.head.parameters(), cfg.grad_clip)
            self.opt.step()
            self.step += 1
            losses.append(loss.item())
            if self.step % cfg.ckpt_every == 0 or self.step == cfg.max_steps:
                self.save()
            if self.step % cfg.log_every == 0:
                print(f"[solvation] step {self.step} loss {losses[-1]:.4f}", flush=True)
            if on_step is not None:
                on_step(self.step, losses[-1])
        return losses

    @torch.no_grad()
    def predict(self, examples: list[Example]) -> np.ndarray:
        self.head.eval()
        out = []
        for i in range(0, len(examples), self.cfg.batch_size):
            solute, solvent, _ = collate_examples(examples[i:i + self.cfg.batch_size])
            out.append(self.head(solute.to(self.device), solvent.to(self.device)).cpu().numpy())
        return np.concatenate(out)

    def evaluate(self, examples: list[Example]) -> dict:
        return regression_metrics(self.predict(examples), np.array([e.target for e in examples]))


def embed_conformer(smiles: str, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(mol, randomSeed=seed) < 0:
        raise ValueError(f"conformer embedding failed for {smiles!r}")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol)
    z = torch.tensor([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=torch.long)
    return z, torch.tensor(mol.GetConformer().GetPositions(), dtype=torch.get_default_dtype())


def build_examples(solutes: list[str], solvents: list[str], targets: list[float]) -> list[Example]:
    cache: dict[str, tuple] = {}
    for s in set(solutes) | set(solvents):
        cache[s] = embed_conformer(s)
    return [Example(*cache[a], *cache[b], float(t)) for a, b, t in zip(solutes, solvents, targets)]


def load_dataset(name: str, kind: str, seed: int, freesolv_path: str | None = None):
    # Returns (records, split, solute smiles, solvent smiles, dG in kcal/mol); the split modules own the protocol.
    from baselines.datasets import freesolv_splits, solvtum_splits

    if name == "freesolv":
        recs, split = freesolv_splits.load_freesolv_split(kind, seed, freesolv_path)
        return recs, split, [r.smiles for r in recs], [r.solvent_smiles for r in recs], [r.exp_dG for r in recs]
    loader = {"solvtum": solvtum_splits.load_solvtum_split, "combined": solvtum_splits.load_combined_split}[name]
    recs, split = loader(kind, seed)
    return recs, split, [r.solute_smiles for r in recs], [r.solvent_smiles for r in recs], [r.exp_dG_kcal_per_mol for r in recs]


def base_parser(description: str) -> argparse.ArgumentParser:
    t = TrainConfig()
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--dataset", choices=("freesolv", "solvtum", "combined"), default="freesolv")
    p.add_argument("--split-kind", default="random", help="freesolv: random|scaffold; solvtum and combined: random|solute|solvent")
    p.add_argument("--freesolv-path", default=None)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-steps", type=int, default=t.max_steps)
    p.add_argument("--batch-size", type=int, default=t.batch_size)
    p.add_argument("--lr", type=float, default=t.lr)
    p.add_argument("--backbone-lr-mult", type=float, default=t.backbone_lr_mult)
    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument("--loss", choices=LOSSES, default=t.loss)
    p.add_argument("--ckpt-every", type=int, default=t.ckpt_every)
    p.add_argument("--hidden-dim", type=int, default=HeadConfig.hidden_dim)
    p.add_argument("--pool", choices=POOLS, default=HeadConfig.pool)
    p.add_argument("--limit", type=int, default=0, help="keep only the first N records (smoke runs)")
    return p


def dataset_checksum(solutes: list, solvents: list, targets: list, split) -> str:
    parts = [solutes, solvents, targets, [list(map(int, getattr(split, k))) for k in ("train", "val", "test")]]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def run_experiment(model: str, extractor: nn.Module, a: argparse.Namespace) -> dict:
    from baselines.evaluation.gaff_column import gaff_column_metrics

    recs, split, solutes, solvents, targets = load_dataset(a.dataset, a.split_kind, a.seed, a.freesolv_path)
    ex = build_examples(solutes, solvents, targets)
    pick = lambda idx: [ex[i] for i in idx][:a.limit or None]  # noqa: E731
    head = SolvationHead(extractor, HeadConfig(a.hidden_dim, a.pool))
    train = pick(split.train)
    head.set_target_stats(torch.tensor([e.target for e in train]))
    cfg = TrainConfig(a.lr, a.backbone_lr_mult, a.freeze_backbone, batch_size=a.batch_size, max_steps=a.max_steps, ckpt_every=a.ckpt_every, loss=a.loss, seed=a.seed)
    trainer = Trainer(head, cfg, a.run_dir, train, a.device)
    print(f"[{model}] resumed at step {trainer.step}" if trainer.resume() else f"[{model}] fresh run")
    trainer.fit()
    out = {"model": model, "backbone": getattr(extractor, "description", type(extractor).__name__), "dataset": a.dataset, "split_kind": a.split_kind,
           "seed": a.seed, "steps": trainer.step, "val": trainer.evaluate(pick(split.val)), "test": trainer.evaluate(pick(split.test))}
    if a.dataset == "freesolv":
        out["gaff_column_test"] = gaff_column_metrics(recs, list(split.test)[:a.limit or None])
    from baselines.evaluation.run_eval import provenance
    out["provenance"] = provenance(dataset_checksum(solutes, solvents, targets, split), {"model": model, "args": vars(a)})
    with open(os.path.join(a.run_dir, "metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


def cli_main(model: str, description: str, add_args, build_extractor, argv: list[str] | None = None) -> int:
    p = base_parser(description)
    add_args(p)
    a = p.parse_args(argv)
    torch.manual_seed(a.seed)
    run_experiment(model, build_extractor(a), a)
    return 0
