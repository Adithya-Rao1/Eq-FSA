"""E2b SN2 loader: sn2_reactions.npz (padded arrays R, Z, E, F, N, Q) with md5 verification; energies eV, forces eV/Angstrom."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

SN2_MD5 = "bc0f4c8a9736f6df30ae3d9214f05225"
SN2_BYTES = 119254567
SN2_KEYS = ("R", "Z", "E", "F", "N", "Q")


@dataclass
class SN2Data:
    positions: np.ndarray
    numbers: np.ndarray
    n_atoms: np.ndarray
    energies: np.ndarray
    forces: np.ndarray
    charges: np.ndarray

    def __len__(self) -> int:
        return len(self.energies)


def file_digests(path: str) -> dict[str, str]:
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            md5.update(block)
            sha.update(block)
    return {"md5": md5.hexdigest(), "sha256": sha.hexdigest()}


def load_sn2(path: str, expected_md5: str | None = SN2_MD5, max_frames: int | None = None) -> SN2Data:
    if expected_md5 is not None:
        got = file_digests(path)["md5"]
        if got != expected_md5:
            raise ValueError(f"{path}: md5 {got} != expected {expected_md5}")
    with np.load(path) as data:
        missing = [k for k in SN2_KEYS if k not in data.files]
        if missing:
            raise KeyError(f"{path}: missing arrays {missing}; found {data.files}")
        sl = slice(None, max_frames)
        arrays = {k: np.asarray(data[k][sl]) for k in SN2_KEYS}
    n_atoms = arrays["N"].astype(np.int64).reshape(-1)
    numbers = arrays["Z"].astype(np.int64)
    real = np.arange(numbers.shape[1])[None, :] < n_atoms[:, None]
    if not np.array_equal(numbers > 0, real):
        raise ValueError(f"{path}: Z padding is not trailing zeros consistent with N")
    return SN2Data(
        arrays["R"].astype(np.float64), numbers, n_atoms,
        arrays["E"].astype(np.float64).reshape(-1), arrays["F"].astype(np.float64), arrays["Q"].astype(np.float64).reshape(-1),
    )


def elements_present(data: SN2Data) -> list[int]:
    return sorted(int(z) for z in np.unique(data.numbers) if z > 0)
