"""L9: SN2 npz loader checksum, shapes and padding checks on a tiny fixture."""
from __future__ import annotations

import numpy as np
import pytest

from baselines.datasets.sn2 import elements_present, file_digests, load_sn2


def _write(path, n_atoms):
    f, a = len(n_atoms), 5
    rng = np.random.default_rng(0)
    z = np.zeros((f, a), dtype=np.int64)
    for i, n in enumerate(n_atoms):
        z[i, :n] = [6, 1, 1, 17, 53][:n]
    np.savez(path, R=rng.normal(size=(f, a, 3)), Z=z, E=rng.normal(size=(f, 1)), F=rng.normal(size=(f, a, 3)), N=np.array(n_atoms), Q=np.full((f, 1), -1.0))


def test_shapes_checksum_and_elements(tmp_path):
    path = str(tmp_path / "sn2.npz")
    _write(path, [5, 4, 5])
    md5 = file_digests(path)["md5"]
    data = load_sn2(path, expected_md5=md5)
    assert len(data) == 3 and data.positions.shape == (3, 5, 3) and data.forces.shape == (3, 5, 3)
    assert data.energies.shape == (3,) and data.n_atoms.tolist() == [5, 4, 5]
    assert elements_present(data) == [1, 6, 17, 53]
    assert len(load_sn2(path, expected_md5=md5, max_frames=2)) == 2


def test_wrong_md5_and_bad_padding_are_rejected(tmp_path):
    path = str(tmp_path / "sn2.npz")
    _write(path, [5, 4])
    with pytest.raises(ValueError, match="md5"):
        load_sn2(path, expected_md5="0" * 32)
    z = np.load(path)["Z"].copy()
    z[1, 1] = 0
    np.savez(path, **{**dict(np.load(path)), "Z": z})
    with pytest.raises(ValueError, match="padding"):
        load_sn2(path, expected_md5=None)
