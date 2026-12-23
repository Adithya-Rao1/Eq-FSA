"""L9 for the shared xyz helpers, E2f water and E2h phosphorene on tiny extxyz fixtures."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

pytest.importorskip("ase")
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from baselines.datasets import water

RNG = np.random.default_rng(0)


def _frames(n: int, force_key: str, config_types: list[str] | None = None) -> list[Atoms]:
    out = []
    for i in range(n):
        a = Atoms("OH2", positions=RNG.normal(size=(3, 3)), cell=np.diag([6.0, 7.0, 8.0]), pbc=True)
        if force_key == "forces":
            a.calc = SinglePointCalculator(a, energy=-1.5 * (i + 1), forces=RNG.normal(size=(3, 3)))
        else:
            a.info["energy"] = -1.5 * (i + 1)
            a.arrays[force_key] = RNG.normal(size=(3, 3))
        if config_types:
            a.info["config_type"] = config_types[i]
        out.append(a)
    return out


def _fixture(tmp_path, rel, frames):
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, frames, format="extxyz")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return {rel: {"path": rel, "sha256": sha, "frames": len(frames)}}


@pytest.mark.parametrize("force_key", ["force", "forces"])
def test_water_shapes_labels_and_charge(tmp_path, force_key):
    frames = _frames(6, force_key)
    manifest = _fixture(tmp_path, "longrange/e2f_water/water.xyz", frames)
    out = water.load_water(root=tmp_path, manifest=manifest)
    assert set(out) == {"train"}
    lab = out["train"]
    b = lab.batch
    assert b.positions.shape == (18, 3) and b.cell.shape == (6, 3, 3) and b.charge.shape == (6,)
    assert torch.all(b.charge == 0) and bool(b.pbc.all())
    assert b.atomic_numbers.tolist() == [8, 1, 1] * 6
    assert torch.allclose(lab.energy, torch.tensor([-1.5 * (i + 1) for i in range(6)], dtype=torch.float64))
    ref = np.concatenate([a.calc.results["forces"] if force_key == "forces" else a.arrays[force_key] for a in frames])
    assert np.allclose(lab.forces.numpy(), ref)
    assert torch.allclose(b.cell[0], torch.diag(torch.tensor([6.0, 7.0, 8.0], dtype=torch.float64)))


def test_checksum_mismatch_and_frame_count_are_rejected(tmp_path):
    rel = "longrange/e2f_water/water.xyz"
    manifest = _fixture(tmp_path, rel, _frames(3, "force"))
    bad = {rel: {**manifest[rel], "sha256": "0" * 64}}
    with pytest.raises(ValueError, match="sha256"):
        water.load_water(root=tmp_path, manifest=bad)
    wrong = {rel: {**manifest[rel], "frames": 4}}
    with pytest.raises(ValueError, match="manifest says 4"):
        water.load_water(root=tmp_path, manifest=wrong)


def test_rpbe_split_is_fixed_and_disjoint(tmp_path):
    manifest = _fixture(tmp_path, "longrange/e2f_water_rpbe/H2O_RPBE-D3.xyz", _frames(10, "force"))
    cfg = water.SplitConfig(n_val=0, n_test=3, seed=0)
    a = water.load_water_rpbe(root=tmp_path, manifest=manifest, split=cfg)
    b = water.load_water_rpbe(root=tmp_path, manifest=manifest, split=cfg)
    assert a["train"].energy.numel() == 7 and a["test"].energy.numel() == 3
    assert torch.equal(a["test"].energy, b["test"].energy)
    assert not set(a["train"].energy.tolist()) & set(a["test"].energy.tolist())


def test_split_indices_partition():
    idx = water.split_indices(20, water.SplitConfig(n_val=4, n_test=5, seed=1))
    assert sorted(idx["train"] + idx["val"] + idx["test"]) == list(range(20))
    assert (len(idx["train"]), len(idx["val"]), len(idx["test"])) == (11, 4, 5)


def test_phosphorene_keeps_only_that_config_type(tmp_path):
    types = ["phosphorene", "2D", "phosphorene", "rss_005"]
    manifest = _fixture(tmp_path, "longrange/e2h/P_GAP_20_fitting_data.xyz", _frames(4, "forces", types))
    out = water.load_phosphorene(root=tmp_path, manifest=manifest)
    assert out["train"].energy.tolist() == [-1.5, -4.5]
    assert out["train"].batch.num_graphs == 2


def test_real_manifest_has_the_water_and_phosphorene_entries():
    m = water.load_manifest()
    assert m["longrange/e2f_water/water.xyz"]["frames"] == 1593
    assert m["longrange/e2h/P_GAP_20_fitting_data.xyz"]["sha256"]
