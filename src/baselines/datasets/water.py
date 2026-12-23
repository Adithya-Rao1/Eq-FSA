"""Extended-XYZ loaders for E2f bulk water and E2h phosphorene, plus the checksum and labeled-batch helpers the other E2 loaders share."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from baselines.contract.batch import Batch, collate

MANIFEST_PATH = Path(__file__).resolve().parents[1] / "data" / "manifests" / "e2_longrange.json"
DATA_ROOT_ENV = "EQFSA_DATA_ROOT"
HASH_CHUNK_BYTES = 1 << 22
PHOSPHORENE_CONFIG_TYPE = "phosphorene"


@dataclass
class Labeled:
    batch: Batch
    energy: Tensor  # (B,) eV
    forces: Tensor  # (N,3) eV/A
    meta: list[dict] = field(default_factory=list)


@dataclass
class SplitConfig:
    n_val: int = 0
    n_test: int = 0
    seed: int = 0


WATER_SPLIT = SplitConfig(n_val=0, n_test=0)
WATER_RPBE_SPLIT = SplitConfig(n_val=0, n_test=50, seed=0)


def data_root() -> Path:
    return Path(os.environ.get(DATA_ROOT_ENV, Path.home() / "scratch" / "data"))


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, dict]:
    return {e["path"]: e for e in json.loads(Path(path).read_text())["entries"]}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(HASH_CHUNK_BYTES):
            h.update(chunk)
    return h.hexdigest()


def checked_path(rel: str, root: Path | None = None, manifest: dict[str, dict] | None = None, verify: bool = True) -> tuple[Path, dict]:
    entry = (manifest if manifest is not None else load_manifest())[rel]
    path = Path(root if root is not None else data_root()) / rel
    if verify and file_sha256(path) != entry["sha256"]:
        raise ValueError(f"sha256 mismatch for {path}")
    return path, entry


def check_frame_count(n: int, entry: dict, name: str) -> None:
    if entry.get("frames") is not None and n != entry["frames"]:
        raise ValueError(f"{name}: read {n} frames, manifest says {entry['frames']}")


def labels_of(atoms) -> tuple[float, np.ndarray]:
    res = atoms.calc.results if atoms.calc is not None else {}
    energy = res.get("energy", atoms.info.get("energy"))
    forces = res.get("forces", atoms.arrays.get("forces", atoms.arrays.get("force")))
    if energy is None or forces is None:
        raise ValueError("frame has no energy or forces")
    return float(energy), np.asarray(forces, dtype=np.float64)


def structure_from_atoms(atoms, charge: float) -> dict:
    energy, forces = labels_of(atoms)
    return {
        "positions": atoms.get_positions(), "atomic_numbers": atoms.get_atomic_numbers(),
        "cell": np.asarray(atoms.cell.array).T, "pbc": np.asarray(atoms.pbc, dtype=bool),
        "charge": float(charge), "energy": energy, "forces": forces,
    }


def read_xyz(path: Path, charge_of=lambda atoms: 0.0, index=":") -> list[dict]:
    from ase.io import read

    return [structure_from_atoms(a, charge_of(a)) for a in read(path, index=index)]


def to_labeled(structures: list[dict], meta: list[dict] | None = None, dtype: torch.dtype = torch.float64) -> Labeled:
    batch = collate(structures, dtype=dtype)
    energy = torch.tensor([s["energy"] for s in structures], dtype=dtype)
    forces = torch.cat([torch.as_tensor(np.asarray(s["forces"]), dtype=dtype) for s in structures])
    return Labeled(batch, energy, forces, meta if meta is not None else [{} for _ in structures])


def split_indices(n: int, cfg: SplitConfig) -> dict[str, list[int]]:
    perm = np.random.default_rng(cfg.seed).permutation(n).tolist()
    test, val = perm[: cfg.n_test], perm[cfg.n_test : cfg.n_test + cfg.n_val]
    return {"train": sorted(perm[cfg.n_test + cfg.n_val :]), "val": sorted(val), "test": sorted(test)}


def split_labeled(structures: list[dict], cfg: SplitConfig) -> dict[str, Labeled]:
    return {k: to_labeled([structures[i] for i in idx]) for k, idx in split_indices(len(structures), cfg).items() if idx}


def load_water(rel: str = "longrange/e2f_water/water.xyz", root: Path | None = None, manifest: dict | None = None,
               verify: bool = True, split: SplitConfig = WATER_SPLIT) -> dict[str, Labeled]:
    path, entry = checked_path(rel, root, manifest, verify)
    structures = read_xyz(path)
    check_frame_count(len(structures), entry, rel)
    return split_labeled(structures, split)


def load_water_rpbe(root: Path | None = None, manifest: dict | None = None, verify: bool = True,
                    split: SplitConfig = WATER_RPBE_SPLIT) -> dict[str, Labeled]:
    return load_water("longrange/e2f_water_rpbe/H2O_RPBE-D3.xyz", root, manifest, verify, split)


def load_phosphorene(root: Path | None = None, manifest: dict | None = None, verify: bool = True,
                     split: SplitConfig = SplitConfig(n_val=0, n_test=0)) -> dict[str, Labeled]:
    from ase.io import read

    path, entry = checked_path("longrange/e2h/P_GAP_20_fitting_data.xyz", root, manifest, verify)
    frames = read(path, index=":")
    check_frame_count(len(frames), entry, "e2h")
    keep = [a for a in frames if a.info.get("config_type") == PHOSPHORENE_CONFIG_TYPE]
    return split_labeled([structure_from_atoms(a, 0.0) for a in keep], split)
