"""VASP ML_AB reader, extended-XYZ converter and loader for E2d liquid NaCl."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from baselines.datasets.water import SplitConfig, split_labeled, check_frame_count, checked_path

MLAB_REL = "longrange/e2d/ML_AB_NaCl_liquid"
MLAB_SPLIT = SplitConfig(n_val=101, n_test=102, seed=0)
CONFIG_MARK = "Configuration num."
SECTION_RULE = "-" * 10
BLOCK_RULES = ("=", "*")


def _sections(lines: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    i = 0
    while i < len(lines) - 1:
        if lines[i + 1].startswith(SECTION_RULE) and lines[i].strip() and not lines[i].startswith("-"):
            title, body = lines[i].strip(), []
            i += 2
            while i < len(lines) and not lines[i].startswith(BLOCK_RULES):
                body.append(lines[i])
                i += 1
            out.setdefault(title, body)
        else:
            i += 1
    return out


def _floats(rows: list[str]) -> np.ndarray:
    return np.array([[float(x) for x in r.split()] for r in rows if r.strip()])


def parse_config(lines: list[str]) -> dict:
    from ase.data import atomic_numbers

    sec = _sections(lines)
    numbers = []
    for row in sec["Atom types and atom numbers"]:
        if row.strip():
            symbol, count = row.split()
            numbers += [atomic_numbers[symbol]] * int(count)
    lattice = _floats(sec["Primitive lattice vectors (ang.)"])
    positions = _floats(sec["Atomic positions (ang.)"])
    forces = _floats(sec["Forces (eV ang.^-1)"])
    if not (len(numbers) == len(positions) == len(forces)):
        raise ValueError("ML_AB configuration atom counts disagree")
    return {
        "positions": positions, "atomic_numbers": np.array(numbers), "cell": lattice.T,
        "pbc": np.ones(3, dtype=bool), "charge": 0.0, "forces": forces,
        "energy": float(sec["Total energy (eV)"][0].split()[0]),
    }


def read_mlab(path: Path) -> list[dict]:
    text = Path(path).read_text().splitlines()
    starts = [i for i, ln in enumerate(text) if ln.strip().startswith(CONFIG_MARK)]
    ends = starts[1:] + [len(text)]
    return [parse_config(text[a:b]) for a, b in zip(starts, ends)]


def write_extxyz(structures: list[dict], path: Path) -> None:
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    frames = []
    for s in structures:
        a = Atoms(numbers=s["atomic_numbers"], positions=s["positions"], cell=np.asarray(s["cell"]).T, pbc=s["pbc"])
        a.calc = SinglePointCalculator(a, energy=s["energy"], forces=s["forces"])
        a.info["charge"] = s["charge"]
        frames.append(a)
    write(path, frames, format="extxyz")


def load_nacl(root: Path | None = None, manifest: dict | None = None, verify: bool = True,
              split: SplitConfig = MLAB_SPLIT) -> dict:
    path, entry = checked_path(MLAB_REL, root, manifest, verify)
    structures = read_mlab(path)
    check_frame_count(len(structures), entry, MLAB_REL)
    return split_labeled(structures, split)


def main(argv: list[str]) -> None:
    src, dst = Path(argv[0]), Path(argv[1])
    write_extxyz(read_mlab(src), dst)


if __name__ == "__main__":
    main(sys.argv[1:])
