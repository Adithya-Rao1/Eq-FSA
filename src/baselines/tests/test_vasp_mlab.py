"""L9 for the VASP ML_AB reader, extended-XYZ converter and NaCl loader on a hand-written two-atom-type fixture."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

pytest.importorskip("ase")
from ase.io import read

from baselines.datasets import vasp_mlab

BLOCK = "=" * 50
STAR = "*" * 50
DASH = "-" * 50
LATTICE = np.array([[8.0, 0.0, 0.0], [1.0, 9.0, 0.0], [0.5, 0.25, 10.0]])
N_NA, N_CL = 2, 1


def _rows(a):
    return "\n".join("  " + "   ".join(f"{x:.12E}" for x in r) for r in a)


def _config(num, seed):
    rng = np.random.default_rng(seed)
    pos, frc = rng.uniform(0, 5, size=(N_NA + N_CL, 3)), rng.normal(size=(N_NA + N_CL, 3))
    text = f"""{STAR}
     Configuration num.      {num}
{BLOCK}
     System name
{DASH}
     melt of bcc
{BLOCK}
     The number of atom types
{DASH}
       2
{BLOCK}
     The number of atoms
{DASH}
        {N_NA + N_CL}
{STAR}
     Atom types and atom numbers
{DASH}
     Na     {N_NA}
     Cl     {N_CL}
{BLOCK}
     Primitive lattice vectors (ang.)
{DASH}
{_rows(LATTICE)}
{BLOCK}
     Atomic positions (ang.)
{DASH}
{_rows(pos)}
{BLOCK}
     Total energy (eV)
{DASH}
  {-10.0 * num:.12E}
{BLOCK}
     Forces (eV ang.^-1)
{DASH}
{_rows(frc)}
{BLOCK}
     Stress (kbar)
{DASH}
     XX YY ZZ
{DASH}
  -22.8   -23.1   -22.3
{DASH}
     XY YZ ZX
{DASH}
  -1.0   0.4   1.3
"""
    return text, pos, frc


def _write_mlab(path, n):
    header = f""" 1.0 Version
{STAR}
     The number of configurations
{DASH}
       {n}
"""
    parts, ref = [header], []
    for k in range(1, n + 1):
        text, pos, frc = _config(k, k)
        parts.append(text)
        ref.append((pos, frc))
    path.write_text("".join(parts))
    return ref


def test_read_mlab_parses_cell_positions_forces_energy_and_species(tmp_path):
    path = tmp_path / "ML_AB"
    ref = _write_mlab(path, 3)
    frames = vasp_mlab.read_mlab(path)
    assert len(frames) == 3
    assert frames[0]["atomic_numbers"].tolist() == [11, 11, 17]
    assert np.allclose(frames[1]["cell"], LATTICE.T) and frames[2]["pbc"].all() and frames[2]["charge"] == 0.0
    assert np.allclose(frames[2]["positions"], ref[2][0]) and np.allclose(frames[2]["forces"], ref[2][1])
    assert [f["energy"] for f in frames] == pytest.approx([-10.0, -20.0, -30.0])


def test_converter_roundtrips_through_extxyz(tmp_path):
    src = tmp_path / "ML_AB"
    _write_mlab(src, 2)
    dst = tmp_path / "out.xyz"
    vasp_mlab.main([str(src), str(dst)])
    atoms = read(dst, index=":")
    orig = vasp_mlab.read_mlab(src)
    assert len(atoms) == 2
    for a, o in zip(atoms, orig):
        assert np.allclose(a.positions, o["positions"]) and np.allclose(a.cell.array, o["cell"].T)
        assert a.get_potential_energy() == pytest.approx(o["energy"]) and np.allclose(a.get_forces(), o["forces"])


def test_load_nacl_split_batch_and_checksum(tmp_path):
    rel = vasp_mlab.MLAB_REL
    path = tmp_path / rel
    path.parent.mkdir(parents=True)
    _write_mlab(path, 10)
    entry = {"path": rel, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "frames": 10}
    cfg = vasp_mlab.SplitConfig(n_val=2, n_test=0, seed=0)
    out = vasp_mlab.load_nacl(root=tmp_path, manifest={rel: entry}, split=cfg)
    assert out["train"].batch.num_graphs == 8 and out["val"].batch.num_graphs == 2
    assert out["train"].batch.positions.shape == (24, 3) and torch.all(out["train"].batch.charge == 0)
    assert torch.allclose(out["train"].batch.cell[0], torch.tensor(LATTICE.T, dtype=torch.float64))
    with pytest.raises(ValueError, match="manifest says 11"):
        vasp_mlab.load_nacl(root=tmp_path, manifest={rel: {**entry, "frames": 11}}, split=cfg)
    with pytest.raises(ValueError, match="sha256"):
        vasp_mlab.load_nacl(root=tmp_path, manifest={rel: {**entry, "sha256": "0" * 64}}, split=cfg)
