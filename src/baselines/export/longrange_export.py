"""Writes the E2 datasets (cell, pbc and total charge included) as train/val/test extxyz files plus split.json, in the layout the trainer wrappers read."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from baselines.export.extxyz import CHARGES_KEY, ENERGY_KEY, FORCES_KEY, write_extxyz
from baselines.export.record import finish_record, new_seen, sha256_file, track

SPLIT_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class ExportConfig:
    # Applied only to a split the source does not provide: carved from train, seeded.
    val_fraction: float = 0.1
    test_fraction: float = 0.1
    seed: int = 0


def labeled_frames(labeled) -> list[dict]:
    """Frame dicts of a datasets.water.Labeled; the batch cell (columns) becomes rows, a zero cell means a molecule."""
    batch = labeled.batch
    graph = batch.graph_index.numpy()
    positions, numbers = batch.positions.double().numpy(), batch.atomic_numbers.numpy()
    forces = labeled.forces.double().numpy()
    atom_charges = getattr(labeled, "charges", None)  # per-atom reference charges, only on loaders that carry them
    atom_charges = None if atom_charges is None else atom_charges.double().numpy()
    frames = []
    for g in range(batch.num_graphs):
        sel = graph == g
        cell = batch.cell[g].double().numpy().T
        has_cell = bool(np.any(cell))
        meta = labeled.meta[g] if g < len(labeled.meta) else {}
        frames.append({
            "atomic_numbers": numbers[sel].tolist(), "positions": positions[sel], "energy": float(labeled.energy[g]), "forces": forces[sel],
            "charge": float(batch.charge[g]), "cell": cell if has_cell else None, "pbc": batch.pbc[g].numpy() if has_cell else None,
            "tags": {k: str(v) for k, v in meta.items()} or None,
            **({} if atom_charges is None else {"charges": atom_charges[sel]}),
        })
    return frames


def _carve(frames: list[dict], fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    order = np.random.default_rng(seed).permutation(len(frames))
    n = int(round(fraction * len(frames)))
    take = set(order[:n].tolist())
    return [f for i, f in enumerate(frames) if i not in take], [frames[i] for i in sorted(take)]


def complete_splits(frames: dict[str, list[dict]], cfg: ExportConfig) -> tuple[dict[str, list[dict]], list[str]]:
    out, carved = {k: list(v) for k, v in frames.items() if v}, []
    if "train" not in out:
        raise ValueError("a train split is required")
    for name, fraction, seed in (("val", cfg.val_fraction, cfg.seed), ("test", cfg.test_fraction, cfg.seed + 1)):
        if name not in out:
            out["train"], out[name] = _carve(out["train"], fraction, seed)
            carved.append(name)
    return out, carved


def write_splits(frames: dict[str, list[dict]], out_dir: str, dataset: str, split: str, cfg: ExportConfig = ExportConfig(), note: dict | None = None) -> dict:
    frames, carved = complete_splits(frames, cfg)
    record: dict = {
        "dataset": dataset, "split": split, "units": {"energy": "eV", "length": "Angstrom", "forces": "eV/Angstrom"},
        "keys": {"energy": ENERGY_KEY, "forces": FORCES_KEY}, "carved_from_train": carved, "splits": {}, **(note or {}),
    }
    seen = new_seen()
    for name in SPLIT_NAMES:
        for f in frames[name]:
            track(seen, f)
        path = os.path.join(out_dir, f"{name}.xyz")
        n = write_extxyz(path, frames[name])
        record["splits"][name] = {"file": f"{name}.xyz", "n_source": n, "n": n, "max_n": None, "has_forces": all(f.get("forces") is not None for f in frames[name]),
                                  "indices": "all", "sha256": sha256_file(path)}
    finish_record(record, seen)
    if all(f.get("charges") is not None for name in SPLIT_NAMES for f in frames[name]):
        record["keys"]["charges"] = CHARGES_KEY
    with open(os.path.join(out_dir, "split.json"), "w") as fh:
        json.dump(record, fh, indent=1)
    return record


def _labeled(name: str, loader, out_dir: str, export_cfg: ExportConfig, **kw) -> dict:
    splits = loader(**kw)
    return write_splits({k: labeled_frames(v) for k, v in splits.items()}, out_dir, name, name, export_cfg)


def export_dimers(out_dir: str, root: Path | None = None, export_cfg: ExportConfig = ExportConfig(), dimer_cfg=None, **kw) -> dict:
    from baselines.datasets.dimers import load_dimers

    return _labeled("e2a_dimers", load_dimers, out_dir, export_cfg, root=root, cfg=dimer_cfg, **kw)


def export_water(out_dir: str, root: Path | None = None, export_cfg: ExportConfig = ExportConfig(), **kw) -> dict:
    from baselines.datasets.water import load_water

    return _labeled("e2f_water", load_water, out_dir, export_cfg, root=root, **kw)


def export_water_rpbe(out_dir: str, root: Path | None = None, export_cfg: ExportConfig = ExportConfig(), **kw) -> dict:
    from baselines.datasets.water import load_water_rpbe

    return _labeled("e2f_water_rpbe", load_water_rpbe, out_dir, export_cfg, root=root, **kw)


def export_nacl(out_dir: str, root: Path | None = None, export_cfg: ExportConfig = ExportConfig(), **kw) -> dict:
    from baselines.datasets.vasp_mlab import load_nacl

    return _labeled("e2d_nacl", load_nacl, out_dir, export_cfg, root=root, **kw)


def export_dipeptides_spice(out_dir: str, root: Path | None = None, export_cfg: ExportConfig = ExportConfig()) -> dict:
    from baselines.datasets.spice_dipeptides import load_dipeptides_spice

    return _labeled("e2g_dipeptides", load_dipeptides_spice, out_dir, export_cfg, root=root)


def export_dipeptides_xyz(out_dir: str, root: Path | None = None, export_cfg: ExportConfig = ExportConfig(), **kw) -> dict:
    from baselines.datasets.spice_dipeptides import load_dipeptides_xyz

    return _labeled("e2g_dipeptides_crosscheck", load_dipeptides_xyz, out_dir, export_cfg, root=root, **kw)


def export_random_charges(path: str, out_dir: str, export_cfg: ExportConfig = ExportConfig(), rc_cfg=None) -> dict:
    from baselines.datasets.random_charges import RandomChargeConfig, load_random_charges

    d = load_random_charges(path, rc_cfg or RandomChargeConfig())
    frames = [{
        "atomic_numbers": d.numbers[i].tolist(), "positions": d.positions[i], "energy": float(d.energies[i]), "forces": d.forces[i],
        "charge": float(d.charges[i].sum()), "cell": d.cell[i], "pbc": np.ones(3, dtype=bool), "tags": None,
    } for i in range(len(d.energies))]
    train, val = _carve(frames, export_cfg.val_fraction + export_cfg.test_fraction, export_cfg.seed)
    val, test = _carve(val, export_cfg.test_fraction / (export_cfg.val_fraction + export_cfg.test_fraction), export_cfg.seed + 1)
    return write_splits({"train": train, "val": val, "test": test}, out_dir, "e2c_random_charges", "random_80_10_10", export_cfg)


def export_sn2(path: str, out_dir: str, export_cfg: ExportConfig = ExportConfig(), split_cfg=None, max_frames: int | None = None, verify: bool = True) -> dict:
    from baselines.datasets.sn2 import SN2_MD5, load_sn2
    from baselines.datasets.splits.dissimilar import DissimilarConfig, dissimilar_split

    d = load_sn2(path, expected_md5=SN2_MD5 if verify else None, max_frames=max_frames)
    result = dissimilar_split(d.positions, d.numbers, split_cfg or DissimilarConfig())

    def frames(idx):
        return [{
            "atomic_numbers": d.numbers[i, : d.n_atoms[i]].tolist(), "positions": d.positions[i, : d.n_atoms[i]], "energy": float(d.energies[i]),
            "forces": d.forces[i, : d.n_atoms[i]], "charge": float(d.charges[i]), "cell": None, "pbc": None, "tags": None,
        } for i in idx]

    return write_splits({"train": frames(result.train), "test": frames(result.test)}, out_dir, "e2b_sn2", "dissimilar_90_10", export_cfg, {"dissimilar_counts": result.counts()})


def export_ko(name: str, out_dir: str, root: Path | None = None, export_cfg: ExportConfig = ExportConfig(), **kw) -> dict:
    from baselines.datasets.ko_sets import load_ko

    splits = load_ko(name, root=root, test_fraction=export_cfg.test_fraction, seed=export_cfg.seed, **kw)
    return write_splits({k: labeled_frames(v) for k, v in splits.items()}, out_dir, name, "random_90_10", export_cfg)


def export_ko_c10(out_dir: str, root: Path | None = None, export_cfg: ExportConfig = ExportConfig(), **kw) -> dict:
    return export_ko("ko_c10", out_dir, root, export_cfg, **kw)


def export_ko_ag3(out_dir: str, root: Path | None = None, export_cfg: ExportConfig = ExportConfig(), **kw) -> dict:
    return export_ko("ko_ag3", out_dir, root, export_cfg, **kw)


def export_ko_nacl(out_dir: str, root: Path | None = None, export_cfg: ExportConfig = ExportConfig(), **kw) -> dict:
    return export_ko("ko_nacl", out_dir, root, export_cfg, **kw)


def export_ko_aumgo(out_dir: str, root: Path | None = None, export_cfg: ExportConfig = ExportConfig(), **kw) -> dict:
    return export_ko("ko_aumgo", out_dir, root, export_cfg, **kw)
