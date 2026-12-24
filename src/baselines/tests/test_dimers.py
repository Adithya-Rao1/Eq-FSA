"""L9 for the E2a dimer loader on tiny extxyz fixtures with the real field layout."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

pytest.importorskip("ase")
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from baselines.datasets import dimers

CHARGES = {"CC": (1, -1), "CA": (1, 0), "PA": (0, 0), "CP": (-1, 0), "PP": (0, 0), "AA": (0, 0)}
N_TRAIN, N_TEST = 3, 2


def _write(tmp_path, cfg, label_override=None):
    rng = np.random.default_rng(1)
    manifest = {}
    for dimer_id, cls in cfg.classes.items():
        qa, qb = CHARGES[cls]
        for split, n in (("train", N_TRAIN), ("test", N_TEST)):
            frames = []
            for k in range(n):
                a = Atoms("C2H2", positions=rng.normal(size=(4, 3)), cell=np.eye(3) * 30.0, pbc=True)
                a.calc = SinglePointCalculator(a, energy=-10.0 * (dimer_id + 1) - k, forces=rng.normal(size=(4, 3)))
                a.info.update(label=label_override or cls, chargeA=qa, chargeB=qb, distance=5.0 + k, dimer_id=dimer_id,
                              energyA=-6000.5 * (dimer_id + 1), energyB=-7000.25 * (dimer_id + 1), inter_energy=-10.0 * (dimer_id + 1) - k + 13000.75 * (dimer_id + 1))
                frames.append(a)
            rel = f"{cfg.rel_dir}/{split}-id{dimer_id}.xyz"
            path = tmp_path / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            write(path, frames, format="extxyz")
            manifest[rel] = {"path": rel, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "frames": n}
    return manifest


def test_dimer_batches_charge_classes_and_checksums(tmp_path):
    cfg = dimers.DimerConfig()
    manifest = _write(tmp_path, cfg)
    out = dimers.load_dimers(root=tmp_path, manifest=manifest)
    n_cls = len(cfg.classes)
    assert out["train"].batch.num_graphs == N_TRAIN * n_cls and out["test"].batch.num_graphs == N_TEST * n_cls
    assert out["train"].forces.shape == (N_TRAIN * n_cls * 4, 3)
    idx = dimers.class_indices(out["train"])
    assert set(idx) == set(cfg.classes.values()) and all(len(v) == N_TRAIN for v in idx.values())
    charge = out["train"].batch.charge
    assert torch.all(charge[idx["CC"]] == 0) and torch.all(charge[idx["CA"]] == 1) and torch.all(charge[idx["CP"]] == -1)
    assert out["train"].batch.pbc.all()
    assert torch.allclose(out["train"].batch.cell[0], torch.eye(3, dtype=torch.float64) * 30.0)
    assert out["test"].meta[0]["distance"] == 5.0


def test_dimer_label_mismatch_is_rejected(tmp_path):
    cfg = dimers.DimerConfig()
    manifest = _write(tmp_path, cfg, label_override="ZZ")
    with pytest.raises(ValueError, match="label field"):
        dimers.load_dimers(root=tmp_path, manifest=manifest)


def test_dimer_checksum_mismatch_is_rejected(tmp_path):
    cfg = dimers.DimerConfig()
    manifest = _write(tmp_path, cfg)
    first = next(iter(manifest))
    manifest[first] = {**manifest[first], "sha256": "0" * 64}
    with pytest.raises(ValueError, match="sha256"):
        dimers.load_dimers(root=tmp_path, manifest=manifest)
