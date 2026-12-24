"""MACE with Ewald message passing on the scalar channels after every product block; launches mace.cli.run_train with the add-on patched in."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import torch
import torch.nn.functional as nnf
from torch import Tensor, nn

from baselines.longrange.addons.ewald_mp import EwaldMP, EwaldMPConfig
from baselines.trainers import mace_wrapper as mw
from baselines.trainers import train_fraction as tf
from baselines.trainers.batch_clamp import clamp_batch_size
from baselines.trainers.ckpt_guard import drop_unreadable

MODEL_NAME = "mace_ewald"
LAUNCH_FLAG = "--train"
RUN_TRAIN = "mace.cli.run_train"


class _Context:
    def __init__(self, periodic: bool):
        self.periodic = periodic
        self.data: dict[str, Tensor] | None = None


class _SetContext:
    def __init__(self, context: _Context):
        self.context = context

    def __call__(self, module, args):
        self.context.data = args[0]


class _ClearContext:
    def __init__(self, context: _Context):
        self.context = context

    def __call__(self, module, args, output):
        self.context.data = None


class EwaldProduct(nn.Module):
    # Wraps an EquivariantProductBasisBlock; the update goes to the leading 0e channels.
    def __init__(self, product: nn.Module, ewald: EwaldMP, context: _Context):
        super().__init__()
        self.product = product
        self.ewald = ewald
        self._context = context

    def forward(self, node_feats: Tensor, sc: Tensor | None, node_attrs: Tensor) -> Tensor:
        out = self.product(node_feats=node_feats, sc=sc, node_attrs=node_attrs)
        if not self.ewald.enabled:
            return out
        data, n_scalar = self._context.data, self.ewald.n_features
        n_graphs = data["ptr"].numel() - 1
        cell = data["cell"].reshape(-1, 3, 3).transpose(-1, -2)  # MACE rows -> contract columns
        pbc = torch.full((n_graphs, 3), self._context.periodic, dtype=torch.bool, device=out.device)
        charge = torch.zeros(n_graphs, dtype=out.dtype, device=out.device)
        update = self.ewald(out[:, :n_scalar], data["positions"], data["batch"], cell.to(out.dtype), pbc, charge)
        return out + nnf.pad(update, (0, out.shape[-1] - n_scalar))

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if "product" not in self._modules:
                raise
            return getattr(self._modules["product"], name)


def attach_ewald(model: nn.Module, cfg: EwaldMPConfig, periodic: bool = False) -> nn.Module:
    # periodic: every graph uses the data cell; otherwise every graph is a molecule
    ref = next(model.parameters())
    n_scalar = model.products[0].linear.irreps_out[0].mul
    if str(model.products[0].linear.irreps_out[0].ir) != "0e":
        raise ValueError("expected the leading irreps of the product block to be scalars")
    context = _Context(periodic)
    for i, product in enumerate(model.products):
        model.products[i] = EwaldProduct(product, EwaldMP(n_scalar, cfg).to(ref.device, ref.dtype), context)
    model.register_forward_pre_hook(_SetContext(context))
    model.register_forward_hook(_ClearContext(context))
    return model


def patch_mace(cfg: EwaldMPConfig, periodic: bool) -> None:
    from mace.modules import models

    original = models.ScaleShiftMACE.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        attach_ewald(self, cfg, periodic)

    models.ScaleShiftMACE.__init__ = init


def add_ewald_args(p: argparse.ArgumentParser) -> None:
    d = EwaldMPConfig()
    p.add_argument("--ewald-gate", choices=("on", "off"), default="on", help="off: the Ewald update is exactly zero (base MACE)")
    p.add_argument("--ewald-k-cutoff", type=float, default=d.k_cutoff, help="reciprocal-space cutoff in 1/Ang")
    p.add_argument("--ewald-n-rbf", type=int, default=d.n_rbf)
    p.add_argument("--ewald-n-shells", type=int, default=d.n_shells, help="radial k nodes of the non-periodic integral")
    p.add_argument("--ewald-periodic", action="store_true", help="data are periodic cells (default: molecules)")


def config_from_args(a: argparse.Namespace) -> EwaldMPConfig:
    return EwaldMPConfig(k_cutoff=a.ewald_k_cutoff, n_rbf=a.ewald_n_rbf, n_shells=a.ewald_n_shells, enabled=a.ewald_gate == "on")


def ewald_flags(cfg: EwaldMPConfig, periodic: bool) -> list[str]:
    flags = ["--ewald-gate", "on" if cfg.enabled else "off", "--ewald-k-cutoff", str(cfg.k_cutoff), "--ewald-n-rbf", str(cfg.n_rbf),
             "--ewald-n-shells", str(cfg.n_shells)]
    return flags + (["--ewald-periodic"] if periodic else [])


def final_model_path(run_dir: str) -> str:
    return mw.final_model_path(run_dir, MODEL_NAME)


def build_command(data_dir: str, run_dir: str, seed: int, ewald: EwaldMPConfig = EwaldMPConfig(), periodic: bool = False, **kw) -> list[str]:
    cmd = mw.build_command(data_dir, run_dir, seed, name=MODEL_NAME, **kw)
    at = cmd.index(RUN_TRAIN)
    return cmd[:at] + ["baselines.trainers.mace_ewald", LAUNCH_FLAG, *ewald_flags(ewald, periodic)] + cmd[at + 1:]


def run(data_dir: str, run_dir: str, seed: int, dry_run: bool = False, train_fraction: float = 1.0, **kw) -> int:
    if os.path.exists(final_model_path(run_dir)):
        print(f"[mace-ewald] final model exists in {run_dir}; nothing to do")
        return 0
    os.makedirs(run_dir, exist_ok=True)
    drop_unreadable(os.path.join(run_dir, "checkpoints", "*.pt"))
    data_dir = tf.prepare_data_dir(data_dir, run_dir, train_fraction, seed)
    clamp_batch_size(kw, 32, data_dir, run_dir)
    cmd = build_command(data_dir, run_dir, seed, **kw)
    print("[mace-ewald] " + " ".join(cmd))
    return 0 if dry_run else subprocess.call(cmd)


def load_calculator(model_path: str, device: str = "cpu", dtype: str = "float64"):
    return mw.load_calculator(model_path, device=device, dtype=dtype)


def launch_train(argv: list[str]) -> None:
    p = argparse.ArgumentParser()
    add_ewald_args(p)
    a, rest = p.parse_known_args(argv)
    from baselines.trainers import mace_ewald as canonical  # pickled classes must not live in __main__

    canonical.patch_mace(config_from_args(a), a.ewald_periodic)
    from mace.cli.run_train import main as run_train

    sys.argv = [RUN_TRAIN] + rest
    run_train()


def build_parser() -> argparse.ArgumentParser:
    p = mw.build_parser()
    p.description = "Train MACE with Ewald message passing using MACE's native trainer on exported extxyz splits."
    add_ewald_args(p)
    return p


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == LAUNCH_FLAG:
        launch_train(argv[1:])
        return 0
    a = build_parser().parse_args(argv)
    return run(
        a.data_dir, a.run_dir, a.seed, a.dry_run, ewald=config_from_args(a), periodic=a.ewald_periodic, device=a.device, epochs=a.epochs,
        batch_size=a.batch_size, lr=a.lr, r_max=a.r_max, num_channels=a.num_channels, max_l=a.max_l, num_interactions=a.num_interactions,
        forces_weight=a.forces_weight, energy_weight=a.energy_weight, eval_interval=a.eval_interval, train_fraction=a.train_fraction,
    )


if __name__ == "__main__":
    raise SystemExit(main())
