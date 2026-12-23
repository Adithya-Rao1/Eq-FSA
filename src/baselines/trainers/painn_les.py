"""PaiNN with the latent Ewald add-on: a SchNetPack model target that adds the long-range energy after the Atomwise output, trained through the SchNetPack wrapper."""
from __future__ import annotations

import argparse
from dataclasses import asdict

import torch
from torch import Tensor, nn

from baselines.longrange.addons.les import LatentEwald, LesConfig
from baselines.trainers import schnetpack_wrapper as sw
from baselines.trainers import train_fraction as tf

LES_MODES = ("none", "les")
LES_MODEL_TARGET = "baselines.trainers.painn_les.build_les_nnp"
FEATURE_KEY = "scalar_representation"
CHARGE_KEY = "total_charge"


class LesOutput(nn.Module):
    # Output module: inputs[energy_key] += E_lr(scalar_representation, R, cell, pbc); put it after Atomwise and before Forces.
    def __init__(self, addon: LatentEwald, energy_key: str = sw.ENERGY):
        super().__init__()
        self.addon = addon
        self.energy_key = energy_key
        self.model_outputs = None
        self.required_derivatives = None

    def forward(self, inputs: dict[str, Tensor]) -> dict[str, Tensor]:
        if not self.addon.enabled:
            return inputs
        from schnetpack import properties

        graph_index = inputs[properties.idx_m]
        positions = inputs[properties.R]
        num_graphs = int(graph_index.max()) + 1
        cell = inputs.get(properties.cell)
        pbc = inputs.get(properties.pbc)
        cell = positions.new_zeros(num_graphs, 3, 3) if cell is None else cell.reshape(num_graphs, 3, 3).to(positions.dtype)
        pbc = torch.zeros(num_graphs, 3, dtype=torch.bool, device=positions.device) if pbc is None else pbc.reshape(num_graphs, 3)
        charge = inputs.get(CHARGE_KEY)
        charge = positions.new_zeros(num_graphs) if charge is None else charge.reshape(-1).to(positions.dtype)
        e_lr = self.addon(inputs[FEATURE_KEY], positions, graph_index, cell.transpose(-1, -2), pbc, charge)
        inputs[self.energy_key] = inputs[self.energy_key] + e_lr.reshape(inputs[self.energy_key].shape).to(inputs[self.energy_key].dtype)
        return inputs


def build_les_nnp(les: dict | None = None, les_mode: str = "les", **kwargs) -> nn.Module:
    # model._target_ in the SchNetPack experiment config; kwargs are those of NeuralNetworkPotential.
    from schnetpack.model import NeuralNetworkPotential

    if les_mode not in LES_MODES:
        raise ValueError(f"les_mode must be one of {LES_MODES}, got {les_mode!r}")
    if les_mode == "les":
        raw = dict(les or {})
        if "hidden" in raw:
            raw["hidden"] = tuple(raw["hidden"])
        modules = list(kwargs["output_modules"])
        position = next(i for i, m in enumerate(modules) if getattr(m, "output_key", None) == sw.ENERGY) + 1
        addon = LatentEwald(kwargs["representation"].n_atom_basis, LesConfig(**raw))
        kwargs["output_modules"] = modules[:position] + [LesOutput(addon)] + modules[position:]
    return NeuralNetworkPotential(**kwargs)


def run(data_dir: str, run_dir: str, seed: int, dry_run: bool = False, les_mode: str = "les", les_config: LesConfig | None = None, **kw) -> int:
    overrides = dict(kw.pop("overrides", None) or {})
    overrides["model._target_"] = LES_MODEL_TARGET
    overrides["model.les_mode"] = les_mode
    overrides["model.les"] = {**asdict(les_config or LesConfig()), "hidden": list((les_config or LesConfig()).hidden)}
    return sw.run("painn", data_dir, run_dir, seed, dry_run, overrides=overrides, **kw)


def load_calculator(run_dir: str, device: str = "cpu"):
    return sw.load_calculator(run_dir, device)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train PaiNN with a latent Ewald long-range add-on using SchNetPack's native trainer on exported extxyz splits.")
    p.add_argument("--data-dir", required=True, help="directory written by export/export_splits.py")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--cutoff", type=float, default=5.0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--energy-weight", type=float, default=0.01, help="loss weight of the energy term (used when forces are trained)")
    p.add_argument("--forces-weight", type=float, default=0.99)
    tf.add_argument(p)
    p.add_argument("--dry-run", action="store_true", help="build the database and experiment file, print the command, do not train")
    d = LesConfig()
    p.add_argument("--les-mode", choices=LES_MODES, default="les", help="none: plain PaiNN")
    p.add_argument("--les-sigma", type=float, default=d.sigma, help="Gaussian width of the latent charges (A)")
    p.add_argument("--les-dl", type=float, default=d.dl, help="k-grid resolution; k cutoff is 2 pi / dl")
    p.add_argument("--les-hidden", type=int, nargs="+", default=list(d.hidden))
    p.add_argument("--les-output-scale", type=float, default=d.output_scale)
    p.add_argument("--les-remove-self", action="store_true", help="subtract the Gaussian self energy")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    cfg = LesConfig(sigma=a.les_sigma, dl=a.les_dl, hidden=tuple(a.les_hidden), output_scale=a.les_output_scale,
                    remove_self_interaction=a.les_remove_self)
    return run(a.data_dir, a.run_dir, a.seed, a.dry_run, a.les_mode, cfg, device=a.device, epochs=a.epochs, batch_size=a.batch_size,
               lr=a.lr, cutoff=a.cutoff, num_workers=a.num_workers, energy_weight=a.energy_weight, forces_weight=a.forces_weight,
               train_fraction=a.train_fraction)


if __name__ == "__main__":
    raise SystemExit(main())
