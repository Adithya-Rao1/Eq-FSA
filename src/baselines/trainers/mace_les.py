"""MACE with the latent Ewald add-on: a ScaleShiftMACE subclass trained through the native MACE trainer, selected by this module's own CLI."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict

import torch
from e3nn import o3
from mace import modules
from mace.data import AtomicData
from mace.modules.utils import get_outputs

from baselines.longrange.addons.les import LatentEwald, LesConfig
from baselines.trainers import mace_wrapper
from baselines.trainers import train_fraction as tf
from baselines.trainers.batch_clamp import clamp_batch_size
from baselines.trainers.ckpt_guard import drop_unreadable

MODEL_NAME = "mace_les"
ENTRY_SNIPPET = "import sys; from baselines.trainers.mace_les import train_entry; train_entry(sys.argv[1:])"
_DEFAULT_LES = LesConfig()
_BaseMace = modules.ScaleShiftMACE


def attach_pbc(cls=AtomicData) -> None:
    """MACE 0.3.9 neither stores pbc nor keeps the cell of non-periodic axes; add a (1,3) `pbc` field to every AtomicData (idempotent)."""
    original = cls.__dict__["from_config"].__func__
    if getattr(original, "attaches_pbc", False):
        return

    def from_config(klass, config, *args, **kwargs):
        item = original(klass, config, *args, **kwargs)
        item.pbc = torch.tensor(config.pbc if config.pbc is not None else (False,) * 3, dtype=torch.bool).view(1, 3)
        return item

    from_config.attaches_pbc = True
    cls.from_config = classmethod(from_config)


attach_pbc()


def scalar_columns(model: torch.nn.Module) -> torch.Tensor:
    """Columns of the concatenated per-layer node features that are 0e (rotation invariant)."""
    cols, offset = [], 0
    for product in model.products:
        irreps = product.linear.irreps_out
        for (mul, ir), sl in zip(irreps, irreps.slices()):
            if ir == o3.Irrep("0e"):
                cols.extend(range(offset + sl.start, offset + sl.stop))
        offset += irreps.dim
    return torch.tensor(cols, dtype=torch.long)


class ScaleShiftMACELES(_BaseMace):
    def __init__(self, les_config: LesConfig | None = None, **kwargs):
        super().__init__(**kwargs)
        self.register_buffer("les_columns", scalar_columns(self), persistent=False)
        self.les = LatentEwald(len(self.les_columns), les_config or _DEFAULT_LES)

    def forward(
        self, data, training=False, compute_force=True, compute_virials=False, compute_stress=False, compute_displacement=False,
        compute_hessian=False,
    ):
        kwargs = dict(compute_virials=compute_virials, compute_stress=compute_stress, compute_displacement=compute_displacement,
                      compute_hessian=compute_hessian)
        if not self.les.enabled:
            return super().forward(data, training, compute_force=compute_force, **kwargs)
        out = super().forward(data, training, compute_force=False, **{**kwargs, "compute_virials": False, "compute_stress": False,
                                                                       "compute_hessian": False,
                                                                       "compute_displacement": compute_displacement or compute_virials or compute_stress})
        num_graphs = data["ptr"].numel() - 1
        cell = data["cell"].reshape(num_graphs, 3, 3)
        displacement = out["displacement"]
        if compute_virials or compute_stress or compute_displacement:
            cell = cell + cell @ (0.5 * (displacement + displacement.transpose(-1, -2)))
        cell_cols = cell.transpose(-1, -2)
        if "pbc" not in data:
            raise KeyError("batch lacks 'pbc'; build AtomicData after importing baselines.trainers.mace_les")
        e_lr = self.les(
            out["node_feats"][:, self.les_columns], data["positions"], data["batch"], cell_cols,
            data["pbc"].reshape(num_graphs, 3), data["positions"].new_zeros(num_graphs),
        ).to(out["energy"].dtype)
        out["energy"] = out["energy"] + e_lr
        out["interaction_energy"] = out["interaction_energy"] + e_lr
        out["les_energy"] = e_lr
        out["forces"], out["virials"], out["stress"], out["hessian"] = get_outputs(
            energy=out["interaction_energy"], positions=data["positions"], displacement=displacement, cell=data["cell"],
            training=training, compute_force=compute_force, compute_virials=compute_virials, compute_stress=compute_stress,
            compute_hessian=compute_hessian,
        )
        return out


def install(les_config: LesConfig) -> None:
    """Make mace's model builder return ScaleShiftMACELES (`--model MACE` builds a ScaleShiftMACE)."""
    global _DEFAULT_LES
    _DEFAULT_LES = les_config
    modules.ScaleShiftMACE = ScaleShiftMACELES


def final_model_path(run_dir: str) -> str:
    return mace_wrapper.final_model_path(run_dir, MODEL_NAME)


def build_command(data_dir: str, run_dir: str, seed: int, les_config: LesConfig | None = None, **kw) -> list[str]:
    cfg = les_config or LesConfig()
    cmd = mace_wrapper.build_command(data_dir, run_dir, seed, name=MODEL_NAME, **kw)
    head = [sys.executable, "-m", "mace.cli.run_train"]
    assert cmd[:3] == head
    return [sys.executable, "-c", ENTRY_SNIPPET, "--les-json", json.dumps(asdict(cfg))] + cmd[3:]


def run(data_dir: str, run_dir: str, seed: int, dry_run: bool = False, les_config: LesConfig | None = None, train_fraction: float = 1.0, **kw) -> int:
    if os.path.exists(final_model_path(run_dir)):
        print(f"[mace_les] final model exists in {run_dir}; nothing to do")
        return 0
    os.makedirs(run_dir, exist_ok=True)
    drop_unreadable(os.path.join(run_dir, "checkpoints", "*.pt"))
    data_dir = tf.prepare_data_dir(data_dir, run_dir, train_fraction, seed)
    clamp_batch_size(kw, 32, data_dir, run_dir)
    cmd = build_command(data_dir, run_dir, seed, les_config, **kw)
    print("[mace_les] " + " ".join(cmd))
    return 0 if dry_run else subprocess.call(cmd)


def load_calculator(model_path: str, device: str = "cpu", dtype: str = "float64"):
    return mace_wrapper.load_calculator(model_path, device=device, dtype=dtype)


def les_config_from_args(a: argparse.Namespace) -> LesConfig:
    return LesConfig(sigma=a.les_sigma, dl=a.les_dl, hidden=tuple(a.les_hidden), output_scale=a.les_output_scale,
                     remove_self_interaction=a.les_remove_self, enabled=not a.les_off)


def build_parser() -> argparse.ArgumentParser:
    p = mace_wrapper.build_parser()
    p.description = "Train MACE with a latent Ewald long-range add-on using MACE's native trainer on exported extxyz splits."
    d = LesConfig()
    p.add_argument("--les-sigma", type=float, default=d.sigma, help="Gaussian width of the latent charges (A)")
    p.add_argument("--les-dl", type=float, default=d.dl, help="k-grid resolution; k cutoff is 2 pi / dl")
    p.add_argument("--les-hidden", type=int, nargs="+", default=list(d.hidden))
    p.add_argument("--les-output-scale", type=float, default=d.output_scale)
    p.add_argument("--les-remove-self", action="store_true", help="subtract the Gaussian self energy")
    p.add_argument("--les-off", action="store_true", help="gate off: the model is plain MACE")
    return p


def train_entry(argv: list[str]) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--les-json", required=True)
    known, rest = p.parse_known_args(argv)
    raw = json.loads(known.les_json)
    install(LesConfig(**{**raw, "hidden": tuple(raw["hidden"])}))
    from mace.cli.run_train import main as mace_main

    sys.argv = ["run_train", *rest]
    mace_main()


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return run(
        a.data_dir, a.run_dir, a.seed, a.dry_run, les_config_from_args(a), device=a.device, epochs=a.epochs, batch_size=a.batch_size,
        lr=a.lr, r_max=a.r_max, num_channels=a.num_channels, max_l=a.max_l, num_interactions=a.num_interactions,
        forces_weight=a.forces_weight, energy_weight=a.energy_weight, eval_interval=a.eval_interval, train_fraction=a.train_fraction,
    )


if __name__ == "__main__":
    raise SystemExit(main())
