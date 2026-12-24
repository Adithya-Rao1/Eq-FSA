from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("ase")
torch = pytest.importorskip("torch")

from ase import Atoms  # noqa: E402
from ase.calculators.singlepoint import SinglePointCalculator  # noqa: E402
from ase.io import write  # noqa: E402

from baselines.datasets import random_charges as rc  # noqa: E402
from baselines.datasets.dimers import DimerConfig  # noqa: E402
from baselines.datasets.water import to_labeled  # noqa: E402
from baselines.export import longrange_export as lx  # noqa: E402
from baselines.export.extxyz import ENERGY_KEY, FORCES_KEY, frame_charge, frame_is_periodic, read_extxyz  # noqa: E402
from baselines.export.record import sha256_file  # noqa: E402

CELL = np.array([[8.0, 0.0, 0.0], [0.5, 9.0, 0.0], [0.25, 0.5, 10.0]])
MANIFEST_ENTRY = {"sha256": "", "frames": None}


def _atoms(i, pbc=True, cell=CELL, **info):
    a = Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], cell=cell, pbc=pbc)
    a.positions += 0.01 * i
    a.calc = SinglePointCalculator(a, energy=-10.0 - i, forces=np.full((3, 3), 0.1 * i))
    a.info.update(info)
    return a


def _manifest(*rels):
    return {r: dict(MANIFEST_ENTRY) for r in rels}


def _check(out, record, n, periodic, charge=None):
    assert record["periodic"] is periodic
    assert json.load(open(out / "split.json"))["periodic"] is periodic
    total = 0
    for name, info in record["splits"].items():
        atoms = read_extxyz(str(out / info["file"]))
        assert len(atoms) == info["n"] and info["sha256"] == sha256_file(str(out / info["file"]))
        assert all(frame_is_periodic(a) is periodic for a in atoms)
        assert all(FORCES_KEY in a.arrays and ENERGY_KEY in a.info for a in atoms)
        if periodic:
            assert all(np.array_equal(a.cell.array, CELL) for a in atoms)
        if charge is not None:
            assert all(frame_charge(a) == charge for a in atoms)
        total += len(atoms)
    assert total == n
    assert {"species", "fixed_composition", "splits", "atomic_numbers"} <= set(record)


def test_water_export_carries_cell_pbc_and_fills_missing_splits(tmp_path):
    (tmp_path / "data/longrange/e2f_water").mkdir(parents=True)
    write(tmp_path / "data/longrange/e2f_water/water.xyz", [_atoms(i) for i in range(20)], format="extxyz")
    rel = "longrange/e2f_water/water.xyz"
    out = tmp_path / "out"
    rec = lx.export_water(str(out), root=tmp_path / "data", manifest=_manifest(rel), verify=False)
    _check(out, rec, 20, True, charge=0.0)
    assert rec["carved_from_train"] == ["val", "test"]
    assert [rec["splits"][k]["n"] for k in ("train", "val", "test")] == [16, 2, 2]
    first = read_extxyz(str(out / "train.xyz"))[0]
    assert np.array_equal(first.cell.array, CELL) and first.pbc.all()


def test_dimer_export_keeps_class_tags_charge_and_cell(tmp_path):
    root = tmp_path / "data"
    (root / "d").mkdir(parents=True)
    box = np.diag([30.0] * 3)
    for split, n in (("train", 6), ("test", 3)):
        frames = [_atoms(i, cell=box, label="CC", chargeA=1.0, chargeB=-1.0 + (i % 2), distance=3.0 + i,
                         energyA=-7741.80993019298, energyB=-6221.39955938734, inter_energy=0.5 - 0.1 * i) for i in range(n)]
        write(root / f"d/{split}-id0.xyz", frames, format="extxyz")
    manifest = _manifest("d/train-id0.xyz", "d/test-id0.xyz")
    out = tmp_path / "out"
    rec = lx.export_dimers(str(out), root=root, manifest=manifest, verify=False, dimer_cfg=DimerConfig(classes={0: "CC"}, rel_dir="d"))
    train = read_extxyz(str(out / "train.xyz"))
    assert rec["carved_from_train"] == ["val"] and rec["periodic"] is True
    assert sorted(rec["charge_states"]) == [0.0, 1.0]
    assert all(np.array_equal(a.cell.array, box) and a.info["label"] == "CC" for a in train)
    assert rec["splits"]["test"]["n"] == 3
    assert all(float(a.info["energyA"]) == -7741.80993019298 and float(a.info["energyB"]) == -6221.39955938734 and "inter_energy" in a.info for a in train)


def test_nacl_export_uses_the_loader_cell_and_zero_charge(tmp_path, monkeypatch):
    from baselines.datasets import vasp_mlab

    structs = [{"positions": np.random.default_rng(i).random((4, 3)) * 5, "atomic_numbers": np.array([11, 11, 17, 17]), "cell": CELL.T, "pbc": np.ones(3, dtype=bool),
                "charge": 0.0, "forces": np.zeros((4, 3)), "energy": -20.0 - i} for i in range(12)]
    monkeypatch.setattr(vasp_mlab, "read_mlab", lambda path: structs)
    (tmp_path / "data/longrange/e2d").mkdir(parents=True)
    (tmp_path / "data/longrange/e2d/ML_AB_NaCl_liquid").write_text("")
    out = tmp_path / "out"
    rec = lx.export_nacl(str(out), root=tmp_path / "data", manifest=_manifest(vasp_mlab.MLAB_REL), verify=False,
                         split=vasp_mlab.SplitConfig(n_val=2, n_test=2, seed=0))
    _check(out, rec, 12, True, charge=0.0)
    assert np.array_equal(read_extxyz(str(out / "train.xyz"))[0].cell.array, CELL)


def test_random_charge_export_is_periodic_with_zero_net_charge(tmp_path):
    g = np.random.default_rng(0)
    n_frames, n_atoms = 20, 6
    frames = rc.RandomChargeFrames(
        g.random((n_frames, n_atoms, 3)) * 10, np.tile([1, 1, 1, 2, 2, 2], (n_frames, 1)), np.tile([1.0, 1.0, 1.0, -1.0, -1.0, -1.0], (n_frames, 1)),
        np.tile(np.eye(3) * 10.0, (n_frames, 1, 1)), g.random(n_frames), g.random((n_frames, n_atoms, 3)))
    src = tmp_path / "rc.xyz"
    rc.write_extxyz(str(src), frames)
    out = tmp_path / "out"
    rec = lx.export_random_charges(str(src), str(out))
    assert rec["periodic"] is True and rec["charge_states"] == [0.0]
    assert [rec["splits"][k]["n"] for k in ("train", "val", "test")] == [16, 2, 2]
    atoms = read_extxyz(str(out / "val.xyz"))[0]
    assert np.allclose(atoms.cell.array, np.eye(3) * 10.0) and atoms.pbc.all()


def test_sn2_export_is_non_periodic_and_keeps_total_charge_and_fragments(tmp_path):
    g = np.random.default_rng(0)
    n = 80
    z = np.zeros((n, 6), dtype=np.int64)
    z[:40] = [6, 1, 1, 1, 9, 53]
    z[40:, :2] = [1, 9]
    q = np.where(np.arange(n) < 40, -1.0, 0.0)
    path = tmp_path / "sn2.npz"
    np.savez(path, R=g.random((n, 6, 3)) * 4, Z=z, E=g.random(n), F=g.random((n, 6, 3)), N=(z > 0).sum(1), Q=q)
    out = tmp_path / "out"
    rec = lx.export_sn2(str(path), str(out), verify=False)
    assert rec["periodic"] is False and rec["charge_states"] == [-1.0, 0.0] and rec["fixed_composition"] is False
    assert rec["carved_from_train"] == ["val"] and rec["dissimilar_counts"]["test"] == rec["splits"]["test"]["n"]
    sizes = {len(a) for k in ("train", "val", "test") for a in read_extxyz(str(out / f"{k}.xyz"))}
    assert sizes == {2, 6}


def test_dipeptide_xyz_export_takes_total_charge_from_the_mbis_sum(tmp_path):
    root = tmp_path / "data"
    (root / "x").mkdir(parents=True)
    for split, n in (("train", 4), ("val", 2), ("test", 2)):
        frames = []
        for i in range(n):
            a = _atoms(i, pbc=False, cell=None)
            a.arrays["mbi_charges"] = np.array([-0.5, 0.25, 0.25]) + (1.0 if i % 2 else 0.0) * np.array([0.5, 0.25, 0.25])
            frames.append(a)
        write(root / f"x/spice-dipep-dipolar_{split}.xyz", frames, format="extxyz")
    from baselines.datasets import spice_dipeptides as sd

    manifest = _manifest(*(f"{sd.XYZ_REL_DIR}/spice-dipep-dipolar_{s}.xyz" for s in sd.XYZ_SPLITS))
    (root / sd.XYZ_REL_DIR).mkdir(parents=True)
    for s in sd.XYZ_SPLITS:
        (root / "x" / f"spice-dipep-dipolar_{s}.xyz").rename(root / sd.XYZ_REL_DIR / f"spice-dipep-dipolar_{s}.xyz")
    out = tmp_path / "out"
    rec = lx.export_dipeptides_xyz(str(out), root=root, manifest=manifest, verify=False)
    assert rec["periodic"] is False and rec["charge_states"] == [0.0, 1.0] and rec["carved_from_train"] == []


def test_spice_dipeptide_export_writes_charge_and_no_cell(tmp_path, monkeypatch):
    from baselines.datasets import spice_dipeptides as sd

    def fake_pairs(path, cfg):
        s = [{"positions": np.random.default_rng(i).random((3, 3)), "atomic_numbers": np.array([8, 1, 1]), "charge": 0.0, "forces": np.zeros((3, 3)), "energy": -1.0 - i}
             for i in range(30)]
        return s, [cfg.test_pair if i % 5 == 0 else cfg.pairs[1] for i in range(30)]

    monkeypatch.setattr(sd, "read_spice_pairs", fake_pairs)
    out = tmp_path / "out"
    rec = lx.export_dipeptides_spice(str(out), root=tmp_path)
    assert rec["periodic"] is False and rec["charge_states"] == [0.0] and rec["splits"]["test"]["n"] == 6
    assert rec["carved_from_train"] == []


def test_export_needs_a_train_split():
    with pytest.raises(ValueError):
        lx.complete_splits({"test": [{}]}, lx.ExportConfig())


def test_labeled_frames_round_trip_columns_to_rows():
    s = {"positions": np.zeros((2, 3)), "atomic_numbers": np.array([1, 1]), "cell": CELL.T, "pbc": np.array([True, True, False]), "charge": 1.0,
         "energy": 0.0, "forces": np.zeros((2, 3))}
    mol = {**s, "cell": np.zeros((3, 3)), "pbc": np.zeros(3, dtype=bool)}
    frames = lx.labeled_frames(to_labeled([s, mol], [{"label": "A"}, {}]))
    assert np.array_equal(frames[0]["cell"], CELL) and frames[0]["pbc"].tolist() == [True, True, False] and frames[0]["tags"] == {"label": "A"}
    assert frames[1]["cell"] is None and frames[1]["pbc"] is None
