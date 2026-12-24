# Per-element reference fits are minimum-norm, deterministic across fresh processes, and well defined when an element is absent from the train split.
from __future__ import annotations

import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("yaml")

import baselines  # noqa: E402
from baselines.export import export_splits as es  # noqa: E402
from baselines.tests.test_nequip_wrapper import FakeDS  # noqa: E402
from baselines.trainers import lorem_wrapper as lw  # noqa: E402
from baselines.trainers import nequip_wrapper as nw  # noqa: E402
from baselines.trainers.reference_fit import min_norm_references, rank_deficient_references, scan_composition  # noqa: E402

SRC = os.path.dirname(os.path.dirname(os.path.abspath(baselines.__file__)))
REF = np.array([-13.6, -1030.1, -1480.3, -2040.9])


def _rank_deficient():
    # two compositions over four elements: rank 2 of 4
    counts = np.array([[4, 2, 0, 1], [3, 0, 2, 2]] * 6, dtype=float)
    return counts, counts @ REF + 0.01 * np.random.default_rng(0).normal(size=12)


def test_solution_is_the_minimum_norm_one_and_keeps_training_predictions():
    counts, energies = _rank_deficient()
    got = min_norm_references(counts, energies)
    assert np.allclose(got, np.linalg.pinv(counts) @ energies, rtol=0, atol=1e-9)
    assert np.allclose(counts @ got, counts @ np.linalg.lstsq(counts, energies, rcond=None)[0], rtol=0, atol=1e-9)
    # adding any null-space vector keeps the predictions but not the norm
    null = np.linalg.svd(counts)[2][-1]
    assert np.linalg.norm(got + 5 * null) > np.linalg.norm(got) and np.allclose(counts @ (got + 5 * null), counts @ got, atol=1e-9)


def test_absent_element_gets_exactly_zero():
    counts, energies = _rank_deficient()
    padded = np.concatenate([counts, np.zeros((12, 1))], axis=1)
    got = min_norm_references(padded, energies)
    assert got[-1] == 0.0 and np.array_equal(got[:-1], min_norm_references(counts, energies))


_CHILD = (
    "import numpy as np, hashlib; from baselines.trainers.reference_fit import min_norm_references as f; "
    "c = np.array([[4,2,0,1],[3,0,2,2]]*6, dtype=float); e = c @ np.array([-13.6,-1030.1,-1480.3,-2040.9]) + 0.01*np.random.default_rng(0).normal(size=12); "
    "print(hashlib.sha256(f(c, e).tobytes()).hexdigest())"
)


def test_two_fresh_processes_give_bit_identical_values():
    out = [subprocess.run([sys.executable, "-c", _CHILD], capture_output=True, text=True, check=True, env={**os.environ, "PYTHONPATH": SRC}).stdout for _ in range(2)]
    counts, energies = _rank_deficient()
    assert out[0] == out[1] and out[0].strip() == hashlib.sha256(min_norm_references(counts, energies).tobytes()).hexdigest()


class _TrainWithoutCarbon(FakeDS):
    def __init__(self, n, seed, comps):
        super().__init__(n, True, True, seed)
        import torch

        for i, item in enumerate(self.items):
            item["atomic_numbers"] = torch.tensor(comps[i % len(comps)])


def _export_missing_element(tmp_path, monkeypatch):
    ds = (_TrainWithoutCarbon(9, 0, ([8, 1, 1], [8, 8, 1])), _TrainWithoutCarbon(3, 1, ([6, 1, 1],)), _TrainWithoutCarbon(3, 2, ([6, 1, 1],)))
    monkeypatch.setattr(es, "load_splits", lambda *a: ds)
    out = str(tmp_path / "data")
    es.export_splits("x", "s", "root", out)
    return out


def test_scan_composition_matches_ase(tmp_path, monkeypatch):
    from ase.io import read

    from baselines.export.extxyz import ENERGY_KEY

    d = _export_missing_element(tmp_path, monkeypatch)
    counts, energies = scan_composition(os.path.join(d, "train.xyz"))
    frames = read(os.path.join(d, "train.xyz"), ":")
    assert np.allclose(energies, [a.info[ENERGY_KEY] for a in frames], rtol=0, atol=1e-12)
    assert all(np.array_equal(np.bincount(a.numbers, minlength=100), c) for a, c in zip(frames, counts))


def test_nequip_gets_explicit_shifts_when_a_species_is_missing_from_train(tmp_path, monkeypatch):
    d = _export_missing_element(tmp_path, monkeypatch)
    shifts = nw.build_config("nequip", d, str(tmp_path / "r"), 0)["per_species_rescale_shifts"]
    counts, energies = scan_composition(os.path.join(d, "train.xyz"))
    ref = min_norm_references(counts, energies)
    assert shifts == [ref[1], 0.0, ref[8]]  # species order H, C, O


def test_lorem_gets_explicit_baseline_only_for_rank_deficient_train(tmp_path, monkeypatch):
    import yaml

    d = _export_missing_element(tmp_path, monkeypatch)  # two compositions over two present elements: full rank
    assert rank_deficient_references(os.path.join(d, "train.xyz")) is None
    lw.run(d, str(tmp_path / "full"), 0, dry_run=True)
    assert "atomic_baseline" not in yaml.safe_load(open(tmp_path / "full" / lw.OPTIONS_FILE))["architecture"]["training"]
    ds = tuple(_TrainWithoutCarbon(n, i, ([8, 1, 1],)) for i, n in enumerate((9, 3, 3)))  # one composition: rank 1 of 2
    monkeypatch.setattr(es, "load_splits", lambda *a: ds)
    fixed = str(tmp_path / "fixed")
    es.export_splits("x", "s", "root", fixed)
    counts, energies = scan_composition(os.path.join(fixed, "train.xyz"))
    expect = min_norm_references(counts, energies)
    lw.run(fixed, str(tmp_path / "def"), 0, dry_run=True)
    got = yaml.safe_load(open(tmp_path / "def" / lw.OPTIONS_FILE))["architecture"]["training"]["atomic_baseline"]
    assert got == {"energy": {1: expect[1], 8: expect[8]}}
