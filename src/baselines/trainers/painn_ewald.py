"""PaiNN with Ewald message passing added to the scalar features after every mixing block; same CLI as the SchNetPack wrapper."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from dataclasses import asdict

import torch
from torch import Tensor, nn

from baselines.longrange.addons.ewald_mp import EwaldMP, EwaldMPConfig
from baselines.trainers import schnetpack_wrapper as sw
from baselines.trainers import train_fraction as tf
from baselines.trainers.batch_clamp import clamp_batch_size

MODEL = "painn"
MODEL_TARGET = "baselines.trainers.painn_ewald.build_ewald_nnp"
CHARGE_INPUT = "total_charge"


class _Context:
    inputs: dict[str, Tensor] | None = None


class EwaldMixing(nn.Module):
    # Wraps a PaiNNMixing; the Ewald update is added to q after mixing, mu is untouched.
    def __init__(self, mixing: nn.Module, ewald: EwaldMP, context: _Context):
        super().__init__()
        self.mixing = mixing
        self.ewald = ewald
        self._context = context

    def forward(self, q: Tensor, mu: Tensor) -> tuple[Tensor, Tensor]:
        q, mu = self.mixing(q, mu)
        if not self.ewald.enabled:
            return q, mu
        from schnetpack import properties

        x = self._context.inputs
        graph_index = x[properties.idx_m]
        charge = x.get(CHARGE_INPUT)
        charge = torch.zeros(x[properties.cell].shape[0], dtype=q.dtype, device=q.device) if charge is None else charge.reshape(-1)
        cell = x[properties.cell].reshape(-1, 3, 3).transpose(-1, -2)  # SchNetPack rows -> contract columns
        update = self.ewald(q.squeeze(1), x[properties.R], graph_index, cell, x[properties.pbc].reshape(-1, 3), charge)
        return q + update[:, None], mu


class EwaldConditioned(nn.Module):
    def __init__(self, representation: nn.Module, cfg: EwaldMPConfig):
        super().__init__()
        self.representation = representation
        self._context = _Context()
        n_features = representation.n_atom_basis
        representation.mixing = nn.ModuleList(
            EwaldMixing(m, EwaldMP(n_features, cfg), self._context) for m in representation.mixing
        )

    def set_gate(self, enabled: bool) -> None:
        for m in self.representation.mixing:
            m.ewald.enabled = enabled

    def forward(self, inputs: dict[str, Tensor]) -> dict[str, Tensor]:
        self._context.inputs = inputs
        try:
            return self.representation(inputs)
        finally:
            self._context.inputs = None

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if "representation" not in self._modules:
                raise
            return getattr(self._modules["representation"], name)


def build_ewald_nnp(ewald: dict | None = None, **kwargs) -> nn.Module:
    # model._target_ of the SchNetPack config; kwargs of NeuralNetworkPotential.
    from schnetpack.model import NeuralNetworkPotential

    kwargs["representation"] = EwaldConditioned(kwargs["representation"], EwaldMPConfig(**dict(ewald or {})))
    return NeuralNetworkPotential(**kwargs)


def run(data_dir: str, run_dir: str, seed: int, dry_run: bool = False, ewald: EwaldMPConfig = EwaldMPConfig(), train_fraction: float = 1.0, **kw) -> int:
    marker = os.path.join(run_dir, sw.TRAIN_DONE)
    if os.path.exists(marker):
        print(f"[{MODEL}-ewald] {marker} exists; nothing to do")
        return 0
    os.makedirs(run_dir, exist_ok=True)
    data_dir = tf.prepare_data_dir(data_dir, run_dir, train_fraction, seed)
    clamp_batch_size(kw, 10, data_dir, run_dir)
    summary = sw.build_database(data_dir, os.path.join(run_dir, "spk_data"))
    exp = sw.build_experiment(summary, run_dir, seed, **kw)
    exp["model"]["_target_"] = MODEL_TARGET
    exp["model"]["ewald"] = asdict(ewald)
    last = sw.last_checkpoint_path(run_dir)
    if os.path.exists(last):
        exp["run"]["ckpt_path"] = last
        print(f"[{MODEL}-ewald] resuming from {last}")
    cfg_dir = sw.write_experiment(exp, run_dir)
    with open(os.path.join(run_dir, "wrapper.json"), "w") as f:
        json.dump({"model": MODEL, "cutoff": exp["globals"]["cutoff"], "has_forces": summary["has_forces"], "charge": "none", "ewald": asdict(ewald),
                   **tf.record_fields(run_dir, train_fraction)}, f)
    cmd = sw.build_command(cfg_dir, MODEL)
    print(f"[{MODEL}-ewald] " + " ".join(cmd))
    if dry_run:
        return 0
    rc = subprocess.call(cmd)
    if rc == 0:
        open(marker, "w").close()
    return rc


load_calculator = sw.load_calculator


def build_parser() -> argparse.ArgumentParser:
    p = sw.build_parser()
    p.description = "Train PaiNN with Ewald message passing using SchNetPack's native trainer on exported extxyz splits."
    p.set_defaults(model=MODEL)
    next(a for a in p._actions if a.dest == "model").required = False
    defaults = EwaldMPConfig()
    p.add_argument("--ewald-gate", choices=("on", "off"), default="on", help="off: the Ewald update is exactly zero (base PaiNN)")
    p.add_argument("--ewald-k-cutoff", type=float, default=defaults.k_cutoff, help="reciprocal-space cutoff in 1/Ang")
    p.add_argument("--ewald-n-rbf", type=int, default=defaults.n_rbf)
    p.add_argument("--ewald-n-shells", type=int, default=defaults.n_shells, help="radial k nodes of the non-periodic integral")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.model != MODEL or a.charge != "none":
        raise ValueError("painn_ewald supports --model painn without --charge")
    cfg = EwaldMPConfig(k_cutoff=a.ewald_k_cutoff, n_rbf=a.ewald_n_rbf, n_shells=a.ewald_n_shells, enabled=a.ewald_gate == "on")
    return run(a.data_dir, a.run_dir, a.seed, a.dry_run, ewald=cfg, device=a.device, epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, cutoff=a.cutoff,
               num_workers=a.num_workers, energy_weight=a.energy_weight, forces_weight=a.forces_weight,
               train_fraction=a.train_fraction)


if __name__ == "__main__":
    raise SystemExit(main())
