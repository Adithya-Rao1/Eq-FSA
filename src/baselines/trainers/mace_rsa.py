"""MACE with a reciprocal-space attention add-on after the product block of every interaction layer; trains with MACE's native trainer."""
from __future__ import annotations

# Route: ScaleShiftMACE subclass registered in mace.modules before run_train builds the model, so `--model MACE` resolves to it.
# The add-on rides on forward hooks of the product blocks, so the base state_dict keys are unchanged and the extra weights sit in rsa_layers.
# MACE 0.3.9 batches carry no pbc and no total charge. get_neighborhood overwrites each non-periodic lattice vector with
# (max|r| + 1) * 5 * r_max * e_i, so pbc is recovered by matching that value; the charge input is zero.

import argparse
import dataclasses
import json
import os
import subprocess
import sys

import torch
from torch import Tensor

from baselines.longrange.addons.rsa import ReciprocalSpaceAttention, RSAConfig
from baselines.trainers import mace_wrapper as mw
from baselines.trainers import train_fraction as tf
from baselines.trainers.ckpt_guard import drop_unreadable

MODEL_NAME = "mace_rsa"
WORKER_FLAG = "--worker"
_MODEL_CLASS = None


class _Context:
    data: dict | None = None
    r_max: float = 0.0


def infer_pbc(cell_rows: Tensor, positions: Tensor, graph_index: Tensor, r_max: float) -> Tensor:
    # (B,3) bool: True where the lattice vector is not MACE's synthetic vacuum vector.
    peak = positions.abs().amax(dim=-1)
    peak = peak.new_zeros(cell_rows.shape[0]).scatter_reduce(0, graph_index, peak, "amax", include_self=False)
    size = (peak + 1.0) * 5.0 * r_max
    synthetic = size[:, None, None] * torch.eye(3, dtype=cell_rows.dtype, device=cell_rows.device)
    return (cell_rows - synthetic).abs().amax(dim=-1) > 1e-9 * size[:, None]


class _AddOnHook:
    # Picklable forward hook: adds the attention update to the scalar channels of a product block output.
    def __init__(self, addon: ReciprocalSpaceAttention, context: _Context, n_scalar: int):
        self.addon, self.context, self.n_scalar = addon, context, n_scalar

    def __call__(self, module, args, kwargs, out):
        if not self.addon.gate_on:
            return out
        data = self.context.data
        graph_index = data["batch"]
        rows = data["cell"].reshape(-1, 3, 3)
        pbc = infer_pbc(rows, data["positions"], graph_index, self.context.r_max)
        cell = rows.transpose(-1, -2)
        charge = data.get("total_charge", cell.new_zeros(cell.shape[0]))
        update = self.addon(out[:, : self.n_scalar], data["positions"], graph_index, cell, pbc, charge)
        return out + torch.nn.functional.pad(update, (0, out.shape[-1] - self.n_scalar))


def model_class():
    global _MODEL_CLASS
    if _MODEL_CLASS is None:
        from mace.modules.models import ScaleShiftMACE

        class RSAScaleShiftMACE(ScaleShiftMACE):
            default_config = RSAConfig()

            def __init__(self, *args, rsa: RSAConfig | None = None, **kwargs):
                super().__init__(*args, **kwargs)
                cfg = rsa or type(self).default_config
                self._context = _Context()
                self.rsa_layers = torch.nn.ModuleList()
                for product in self.products:
                    irreps = product.linear.irreps_out
                    if irreps[0].ir.l != 0:
                        raise ValueError("RSA needs the first irrep of the node features to be the scalar channels")
                    addon = ReciprocalSpaceAttention(irreps[0].mul, cfg)
                    self.rsa_layers.append(addon)
                    product.register_forward_hook(_AddOnHook(addon, self._context, irreps[0].mul), with_kwargs=True)

            def set_gate(self, on: bool) -> None:
                for layer in self.rsa_layers:
                    layer.set_gate(on)

            def forward(self, data, *args, **kwargs):
                self._context.data, self._context.r_max = data, float(self.r_max)
                try:
                    return super().forward(data, *args, **kwargs)
                finally:
                    self._context.data = None

        RSAScaleShiftMACE.__module__, RSAScaleShiftMACE.__qualname__ = __name__, "RSAScaleShiftMACE"
        _MODEL_CLASS = RSAScaleShiftMACE
    return _MODEL_CLASS


def __getattr__(name: str):
    if name == "RSAScaleShiftMACE":  # lets pickle resolve the class when a saved model is loaded
        return model_class()
    raise AttributeError(name)


def final_model_path(run_dir: str, name: str = MODEL_NAME) -> str:
    return mw.final_model_path(run_dir, name)


def build_command(data_dir: str, run_dir: str, seed: int, *, rsa: RSAConfig = RSAConfig(), name: str = MODEL_NAME, **kw) -> list[str]:
    base = mw.build_command(data_dir, run_dir, seed, name=name, **kw)
    return [sys.executable, "-m", "baselines.trainers.mace_rsa", WORKER_FLAG, "--rsa-json", json.dumps(dataclasses.asdict(rsa)), "--", *base[3:]]


def run(data_dir: str, run_dir: str, seed: int, dry_run: bool = False, train_fraction: float = 1.0, **kw) -> int:
    name = kw.get("name", MODEL_NAME)
    if os.path.exists(final_model_path(run_dir, name)):
        print(f"[mace_rsa] final model exists in {run_dir}; nothing to do")
        return 0
    os.makedirs(run_dir, exist_ok=True)
    drop_unreadable(os.path.join(run_dir, "checkpoints", "*.pt"))
    data_dir = tf.prepare_data_dir(data_dir, run_dir, train_fraction, seed)
    cmd = build_command(data_dir, run_dir, seed, **kw)
    print("[mace_rsa] " + " ".join(cmd))
    return 0 if dry_run else subprocess.call(cmd)


def worker(argv: list[str]) -> int:
    import mace.modules
    from mace.cli import run_train

    import baselines.trainers.mace_rsa as me  # the importable module, not __main__, so pickled models resolve their class

    head, rest = argv[: argv.index("--")], argv[argv.index("--") + 1 :]
    cfg = RSAConfig(**json.loads(head[head.index("--rsa-json") + 1]))
    cls = me.model_class()
    cls.default_config = cfg
    mace.modules.ScaleShiftMACE = cls
    sys.argv = ["run_train", *rest]
    run_train.main()
    return 0


def load_calculator(model_path: str, device: str = "cpu", dtype: str = "float64"):
    model_class()  # defines the class before torch.load unpickles the model
    return mw.load_calculator(model_path, device, dtype)


def build_parser() -> argparse.ArgumentParser:
    p = mw.build_parser()
    p.description = "Train MACE plus reciprocal-space attention with MACE's native trainer on exported extxyz splits."
    d = RSAConfig()
    p.add_argument("--rsa-hidden", type=int, default=d.hidden)
    p.add_argument("--rsa-k-cutoff", type=float, default=d.k_cutoff, help="1/A")
    p.add_argument("--rsa-box-min", type=float, default=d.box_min, help="A, minimum length of a non-periodic axis")
    p.add_argument("--rsa-box-pad", type=float, default=d.box_pad, help="A, vacuum added to the extent of a non-periodic molecule")
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == WORKER_FLAG:
        return worker(argv[1:])
    a = build_parser().parse_args(argv)
    cfg = RSAConfig(hidden=a.rsa_hidden, k_cutoff=a.rsa_k_cutoff, box_min=a.rsa_box_min, box_pad=a.rsa_box_pad)
    return run(
        a.data_dir, a.run_dir, a.seed, a.dry_run, rsa=cfg, device=a.device, epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, r_max=a.r_max,
        num_channels=a.num_channels, max_l=a.max_l, num_interactions=a.num_interactions, forces_weight=a.forces_weight,
        energy_weight=a.energy_weight, eval_interval=a.eval_interval, train_fraction=a.train_fraction,
    )


if __name__ == "__main__":
    raise SystemExit(main())
