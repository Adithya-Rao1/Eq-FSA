"""PaiNN with a reciprocal-space attention add-on after the mixing block of every interaction layer; trains with SchNetPack's native trainer."""
from __future__ import annotations

# Route: model-target factory in the SchNetPack experiment config (as charge_embed does); the add-on rides on forward hooks of
# representation.mixing[i], so the PaiNN weights keep their keys. The database keeps cell and pbc, unlike the plain wrapper's.

import argparse
import dataclasses
import json
import os
import subprocess
import sys
from typing import Mapping

import numpy as np
import torch
from torch import Tensor, nn

from baselines.longrange.addons.charge_embed import CHARGE_INPUT, ChargeConditioned
from baselines.longrange.addons.rsa import ReciprocalSpaceAttention, RSAConfig
from baselines.trainers import schnetpack_wrapper as sw
from baselines.trainers import train_fraction as tf

RSA_MODEL_TARGET = "baselines.trainers.painn_rsa.build_rsa_nnp"
MODEL = "painn"


class _Context:
    inputs: dict | None = None


class _MixingHook:
    # Picklable forward hook: q <- q + update(q) on the (N,1,F) scalar features returned by a PaiNN mixing block.
    def __init__(self, addon: ReciprocalSpaceAttention, context: _Context):
        self.addon, self.context = addon, context

    def __call__(self, module, args, out):
        if not self.addon.gate_on:
            return out
        from schnetpack import properties

        inputs = self.context.inputs
        q, mu = out
        graph_index = inputs[properties.idx_m]
        cell = inputs[properties.cell].reshape(-1, 3, 3).transpose(-1, -2)
        charge = inputs[CHARGE_INPUT].reshape(-1) if CHARGE_INPUT in inputs else cell.new_zeros(cell.shape[0])
        update = self.addon(q[:, 0], inputs[properties.R], graph_index, cell, inputs[properties.pbc].reshape(-1, 3).bool(), charge)
        return q + update[:, None], mu


class RSAConditioned(nn.Module):
    # Wraps a SchNetPack PaiNN (or a ChargeConditioned PaiNN); one add-on per interaction layer.
    def __init__(self, representation: nn.Module, cfg: RSAConfig = RSAConfig()):
        super().__init__()
        self.representation = representation
        self._context = _Context()
        self.rsa_layers = nn.ModuleList()
        for mixing in representation.mixing:
            addon = ReciprocalSpaceAttention(representation.n_atom_basis, cfg)
            self.rsa_layers.append(addon)
            mixing.register_forward_hook(_MixingHook(addon, self._context))

    def set_gate(self, on: bool) -> None:
        for layer in self.rsa_layers:
            layer.set_gate(on)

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


def build_rsa_nnp(rsa: Mapping | None = None, charge_mode: str = "none", **kwargs) -> nn.Module:
    # model._target_ in the SchNetPack experiment config; kwargs are those of NeuralNetworkPotential.
    from schnetpack.model import NeuralNetworkPotential

    if charge_mode not in sw.CHARGE_MODES:
        raise ValueError(f"charge_mode must be one of {sw.CHARGE_MODES}, got {charge_mode!r}")
    representation = kwargs["representation"]
    if not hasattr(representation, "mixing"):
        raise ValueError("RSA is wired into PaiNN's mixing blocks; got a representation without them")
    if charge_mode == "embed":
        representation = ChargeConditioned(representation)
    kwargs["representation"] = RSAConditioned(representation, RSAConfig(**dict(rsa or {})))
    return NeuralNetworkPotential(**kwargs)


def build_database(data_dir: str, out_dir: str, charge: str = "none") -> dict:
    # Same layout as schnetpack_wrapper.build_database, but each structure keeps its cell and pbc.
    from baselines.trainers.spk_launch import ensure_schnetpack_importable

    ensure_schnetpack_importable()
    from ase import Atoms
    from schnetpack.data import ASEAtomsData

    from baselines.export.extxyz import CHARGE_KEY, ENERGY_KEY, FORCES_KEY, frame_charge, read_extxyz

    rec = sw.read_split_record(data_dir)
    frames = {name: read_extxyz(os.path.join(data_dir, f"{name}.xyz")) for name in ("train", "val", "test")}
    has_forces = all(FORCES_KEY in a.arrays for a in frames["train"] + frames["val"] + frames["test"])
    with_charge = charge == "embed"
    atomrefs = None if rec["fixed_composition"] else {sw.ENERGY: sw.fit_atomrefs(frames["train"])}
    os.makedirs(out_dir, exist_ok=True)
    db_path = os.path.join(out_dir, "data.db")
    if os.path.exists(db_path):
        os.remove(db_path)
    units = {sw.ENERGY: "eV", **({sw.FORCES: "eV/Ang"} if has_forces else {}), **({CHARGE_KEY: sw.CHARGE_UNIT} if with_charge else {})}
    db = ASEAtomsData.create(db_path, distance_unit="Ang", property_unit_dict=units, atomrefs=atomrefs)
    bounds, start = {}, 0
    for name in ("train", "val", "test"):
        atoms_list, props = [], []
        for a in frames[name]:
            atoms_list.append(Atoms(numbers=a.get_atomic_numbers(), positions=a.get_positions(), cell=a.get_cell(), pbc=a.get_pbc()))
            p = {sw.ENERGY: np.array([a.info[ENERGY_KEY]], dtype=np.float64)}
            if has_forces:
                p[sw.FORCES] = np.asarray(a.arrays[FORCES_KEY], dtype=np.float64)
            if with_charge:
                p[CHARGE_KEY] = np.array([frame_charge(a)], dtype=np.float64)
            props.append(p)
        db.add_systems(props, atoms_list)
        bounds[name] = list(range(start, start + len(atoms_list)))
        start += len(atoms_list)
    split_path = os.path.join(out_dir, "split.npz")
    np.savez(split_path, train_idx=bounds["train"], val_idx=bounds["val"], test_idx=bounds["test"])
    return {"db": db_path, "split": split_path, "has_forces": has_forces, "fixed_composition": rec["fixed_composition"],
            "n_train": len(bounds["train"]), "n_val": len(bounds["val"]), "n_test": len(bounds["test"]), "charge": charge}


def build_experiment(summary: dict, run_dir: str, seed: int, rsa: RSAConfig = RSAConfig(), **kw) -> dict:
    exp = sw.build_experiment(summary, run_dir, seed, **kw)
    exp["model"]["_target_"] = RSA_MODEL_TARGET
    exp["model"]["rsa"] = dataclasses.asdict(rsa)
    exp["model"]["charge_mode"] = summary.get("charge", "none")
    if exp["model"]["charge_mode"] == "embed":
        exp["data"]["property_units"]["total_charge"] = sw.CHARGE_UNIT
    return exp


def run(data_dir: str, run_dir: str, seed: int, dry_run: bool = False, charge: str = "none", rsa: RSAConfig = RSAConfig(), train_fraction: float = 1.0, **kw) -> int:
    marker = os.path.join(run_dir, sw.TRAIN_DONE)
    if os.path.exists(marker):
        print(f"[painn_rsa] {marker} exists; nothing to do")
        return 0
    if charge not in sw.CHARGE_MODES:
        raise ValueError(f"charge must be one of {sw.CHARGE_MODES}, got {charge!r}")
    os.makedirs(run_dir, exist_ok=True)
    data_dir = tf.prepare_data_dir(data_dir, run_dir, train_fraction, seed)
    summary = build_database(data_dir, os.path.join(run_dir, "spk_data"), charge=charge)
    exp = build_experiment(summary, run_dir, seed, rsa, **kw)
    last = sw.last_checkpoint_path(run_dir)
    if os.path.exists(last):
        exp["run"]["ckpt_path"] = last
        print(f"[painn_rsa] resuming from {last}")
    cfg_dir = sw.write_experiment(exp, run_dir)
    with open(os.path.join(run_dir, "wrapper.json"), "w") as f:
        json.dump({"model": MODEL, "cutoff": exp["globals"]["cutoff"], "has_forces": summary["has_forces"], "charge": charge, "rsa": True,
                   **tf.record_fields(run_dir, train_fraction)}, f)
    cmd = sw.build_command(cfg_dir, MODEL)
    print("[painn_rsa] " + " ".join(cmd))
    if dry_run:
        return 0
    rc = subprocess.call(cmd)
    if rc == 0:
        open(marker, "w").close()
    return rc


def load_calculator(run_dir: str, device: str = "cpu"):
    return sw.load_calculator(run_dir, device)


def build_parser() -> argparse.ArgumentParser:
    p = sw.build_parser()
    p.description = "Train PaiNN plus reciprocal-space attention with SchNetPack's native trainer on exported extxyz splits."
    d = RSAConfig()
    p.add_argument("--rsa-hidden", type=int, default=d.hidden)
    p.add_argument("--rsa-k-cutoff", type=float, default=d.k_cutoff, help="1/A")
    p.add_argument("--rsa-box-min", type=float, default=d.box_min, help="A, minimum length of a non-periodic axis")
    p.add_argument("--rsa-box-pad", type=float, default=d.box_pad, help="A, vacuum added to the extent of a non-periodic molecule")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(["--model", MODEL, *(argv if argv is not None else sys.argv[1:])])
    if a.model != MODEL:
        raise SystemExit(f"painn_rsa trains {MODEL} only")
    cfg = RSAConfig(hidden=a.rsa_hidden, k_cutoff=a.rsa_k_cutoff, box_min=a.rsa_box_min, box_pad=a.rsa_box_pad)
    return run(a.data_dir, a.run_dir, a.seed, a.dry_run, charge=a.charge, rsa=cfg, device=a.device, epochs=a.epochs, batch_size=a.batch_size,
               lr=a.lr, cutoff=a.cutoff, num_workers=a.num_workers, energy_weight=a.energy_weight, forces_weight=a.forces_weight,
               train_fraction=a.train_fraction)


if __name__ == "__main__":
    raise SystemExit(main())
