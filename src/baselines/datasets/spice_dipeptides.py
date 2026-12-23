"""E2g polar dipeptide loaders: our SPICE export (charged-pair dipeptides, glu-arg held out) and the cace-lr-fit xyz split as a cross-check."""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from baselines.config.units import BOHR_TO_ANGSTROM, HARTREE_TO_EV
from baselines.datasets.water import (
    Labeled, SplitConfig, check_frame_count, checked_path, data_root, read_xyz, split_indices, to_labeled,
)

SPICE_REL = "spice/SPICE.hdf5"
XYZ_REL_DIR = "longrange/e2g_dipeptides_crosscheck"
XYZ_SPLITS = ("train", "val", "test")
DIPEPTIDE_SUBSET = "Dipeptides"


@dataclass
class DipeptideConfig:
    positive: tuple[str, ...] = ("arg", "lys", "hip")
    negative: tuple[str, ...] = ("asp", "glu")
    test_pair: str = "glu-arg"
    val_fraction: float = 0.1
    seed: int = 0
    pairs: list[str] = field(init=False)

    def __post_init__(self) -> None:
        self.pairs = [f"{a}-{b}" for p, n in itertools.product(self.positive, self.negative) for a, b in ((p, n), (n, p))]


def pair_of(group_name: str, pairs: list[str]) -> str | None:
    tokens = re.split(r"[^a-z0-9]+", group_name.lower())
    for pair in pairs:
        a, b = pair.split("-")
        if a in tokens and b in tokens and tokens.index(a) < tokens.index(b):
            return pair
    return None


def mbis_total_charge(mbis: np.ndarray) -> float:
    return float(np.round(np.median(mbis[..., 0].sum(axis=1))))


def _text(ds) -> str:
    v = ds[0] if ds.shape else ds[()]
    return v.decode() if isinstance(v, bytes) else str(v)


def read_spice_pairs(hdf5_path: Path, cfg: DipeptideConfig) -> tuple[list[dict], list[str]]:
    import h5py

    structures, pair_names = [], []
    with h5py.File(hdf5_path, "r") as fh:
        for name in fh.keys():
            grp = fh[name]
            if DIPEPTIDE_SUBSET not in _text(grp["subset"]):
                continue
            pair = pair_of(name, cfg.pairs)
            if pair is None:
                continue
            charge = mbis_total_charge(np.asarray(grp["mbis_charges"]))
            z = np.asarray(grp["atomic_numbers"])
            conf = np.asarray(grp["conformations"]) * BOHR_TO_ANGSTROM
            energy = np.asarray(grp["formation_energy"]) * HARTREE_TO_EV
            forces = -np.asarray(grp["dft_total_gradient"]) * HARTREE_TO_EV / BOHR_TO_ANGSTROM
            for k in range(conf.shape[0]):
                structures.append({
                    "positions": conf[k], "atomic_numbers": z, "charge": charge,
                    "energy": float(energy[k]), "forces": forces[k],
                })
                pair_names.append(pair)
    return structures, pair_names


def load_dipeptides_spice(root: Path | None = None, cfg: DipeptideConfig | None = None) -> dict[str, Labeled]:
    cfg = cfg or DipeptideConfig()
    structures, pairs = read_spice_pairs(Path(root if root is not None else data_root()) / SPICE_REL, cfg)
    test_idx = [i for i, p in enumerate(pairs) if p == cfg.test_pair]
    rest = [i for i, p in enumerate(pairs) if p != cfg.test_pair]
    n_val = int(round(cfg.val_fraction * len(rest)))
    order = split_indices(len(rest), SplitConfig(n_val=n_val, n_test=0, seed=cfg.seed))
    idx = {"train": [rest[i] for i in order["train"]], "val": [rest[i] for i in order["val"]], "test": test_idx}
    return {k: to_labeled([structures[i] for i in v], [{"pair": pairs[i]} for i in v]) for k, v in idx.items()}


def xyz_charge(atoms) -> float:
    return float(np.round(atoms.arrays["mbi_charges"].sum()))


def load_dipeptides_xyz(root: Path | None = None, manifest: dict | None = None, verify: bool = True) -> dict[str, Labeled]:
    out = {}
    for split in XYZ_SPLITS:
        rel = f"{XYZ_REL_DIR}/spice-dipep-dipolar_{split}.xyz"
        path, entry = checked_path(rel, root, manifest, verify)
        structures = read_xyz(path, charge_of=xyz_charge)
        check_frame_count(len(structures), entry, rel)
        out[split] = to_labeled(structures)
    return out
