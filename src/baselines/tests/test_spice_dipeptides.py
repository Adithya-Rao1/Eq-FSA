"""L9 for the E2g loaders on a tiny SPICE-layout HDF5 and tiny cace-lr-fit-layout xyz fixtures."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

pytest.importorskip("ase")
h5py = pytest.importorskip("h5py")
from ase import Atoms
from ase.io import write

from baselines.config.units import BOHR_TO_ANGSTROM, HARTREE_TO_EV
from baselines.datasets import spice_dipeptides as sd

N_CONF, N_ATOMS = 10, 4
SUBSET = "SPICE Dipeptides Single Points Dataset v1.3"


def _write_spice(path, names, seed=0):
    rng = np.random.default_rng(seed)
    with h5py.File(path, "w") as fh:
        for name in names:
            g = fh.create_group(name)
            g["subset"] = [SUBSET.encode() if "ala" not in name else b"SPICE PubChem Set 1 Single Points Dataset v1.2"]
            g["atomic_numbers"] = np.array([6, 1, 7, 8])
            g["conformations"] = rng.normal(size=(N_CONF, N_ATOMS, 3))
            g["formation_energy"] = rng.normal(size=N_CONF)
            g["dft_total_gradient"] = rng.normal(size=(N_CONF, N_ATOMS, 3))
            mb = np.zeros((N_CONF, N_ATOMS, 1))
            mb[:, 0, 0] = 1.0
            g["mbis_charges"] = mb


def test_spice_loader_selects_pairs_converts_units_and_holds_out_test_pair(tmp_path):
    names = ["ace-glu-arg-nme", "ace-arg-glu-nme", "ace-asp-lys-nme", "ace-ala-ala-nme"]
    path = tmp_path / sd.SPICE_REL
    path.parent.mkdir(parents=True)
    _write_spice(path, names)
    out = sd.load_dipeptides_spice(root=tmp_path)
    assert out["test"].batch.num_graphs == N_CONF and {m["pair"] for m in out["test"].meta} == {"glu-arg"}
    assert out["val"].batch.num_graphs == 2 and out["train"].batch.num_graphs == 2 * N_CONF - 2
    assert not any(m["pair"] == "glu-arg" for m in out["train"].meta + out["val"].meta)
    assert torch.all(out["test"].batch.charge == 1) and out["test"].batch.cell.shape == (N_CONF, 3, 3)
    with h5py.File(path, "r") as fh:
        g = fh["ace-glu-arg-nme"]
        assert np.allclose(out["test"].energy.numpy(), np.asarray(g["formation_energy"]) * HARTREE_TO_EV)
        assert np.allclose(out["test"].batch.positions.numpy()[:N_ATOMS], np.asarray(g["conformations"])[0] * BOHR_TO_ANGSTROM)
        ref_f = -np.asarray(g["dft_total_gradient"])[0] * HARTREE_TO_EV / BOHR_TO_ANGSTROM
        assert np.allclose(out["test"].forces.numpy()[:N_ATOMS], ref_f)


def test_pair_of_requires_order_and_ignores_unlisted():
    pairs = sd.DipeptideConfig().pairs
    assert len(pairs) == 12 and "glu-arg" in pairs and "arg-glu" in pairs
    assert sd.pair_of("ACE_GLU_ARG_NME", pairs) == "glu-arg"
    assert sd.pair_of("ace-ala-gly-nme", pairs) is None


def _write_xyz_split(tmp_path, split, n, seed):
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n):
        a = Atoms("COHN", positions=rng.normal(size=(4, 3)))
        a.info["energy"] = -5.0 - i
        a.arrays["force"] = rng.normal(size=(4, 3))
        a.arrays["mbi_charges"] = np.array([0.4, -0.3, 0.45, -0.55]) + 0.0 * i
        frames.append(a)
    rel = f"{sd.XYZ_REL_DIR}/spice-dipep-dipolar_{split}.xyz"
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, frames, format="extxyz")
    return rel, {"path": rel, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "frames": n}


def test_xyz_crosscheck_split_counts_charge_and_checksums(tmp_path):
    manifest = dict(_write_xyz_split(tmp_path, s, n, i) for i, (s, n) in enumerate([("train", 5), ("val", 2), ("test", 3)]))
    out = sd.load_dipeptides_xyz(root=tmp_path, manifest=manifest)
    assert [out[s].batch.num_graphs for s in sd.XYZ_SPLITS] == [5, 2, 3]
    assert torch.all(out["test"].batch.charge == 0) and not out["test"].batch.pbc.any()
    rel = f"{sd.XYZ_REL_DIR}/spice-dipep-dipolar_val.xyz"
    manifest[rel] = {**manifest[rel], "sha256": "f" * 64}
    with pytest.raises(ValueError, match="sha256"):
        sd.load_dipeptides_xyz(root=tmp_path, manifest=manifest)
