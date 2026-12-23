from __future__ import annotations

# Format: https://wiki.fysik.dtu.dk/ase/ase/io/formats.html#extxyz

import os
import re
from collections.abc import Iterable, Sequence

import numpy as np

ENERGY_KEY = "REF_energy"
FORCES_KEY = "REF_forces"
CHARGES_KEY = "REF_charges"
CHARGE_KEY = "total_charge"


def _symbol(atomic_number: int) -> str:
    from ase.data import chemical_symbols

    if not 0 < atomic_number < len(chemical_symbols):
        raise ValueError(f"atomic number {atomic_number} is outside the periodic table")
    return chemical_symbols[atomic_number]


_PLAIN_TAG = re.compile(r"^[A-Za-z0-9_.+-]+$")


def _quote(value: str) -> str:
    # ASE's header parser reads an unquoted "[...]" as an array and silently drops the brackets
    value = str(value)
    if _PLAIN_TAG.match(value):
        return value
    if '"' in value or "\n" in value:
        raise ValueError(f"tag value may not contain a double quote or newline: {value!r}")
    return f'"{value}"'


def _lattice_and_pbc(cell, pbc) -> tuple[str, str]:
    # cell: (3,3) with lattice vectors as rows (ASE convention); no cell means a molecule
    if cell is None:
        if pbc is not None and any(pbc):
            raise ValueError("pbc is set but the frame has no cell")
        return "", "F F F"
    cell = np.asarray(cell, dtype=np.float64)
    if cell.shape != (3, 3):
        raise ValueError(f"cell must have shape (3, 3), got {cell.shape}")
    flags = [True] * 3 if pbc is None else [bool(b) for b in pbc]
    if len(flags) != 3:
        raise ValueError(f"pbc must have 3 entries, got {len(flags)}")
    if any(flags) and abs(np.linalg.det(cell)) == 0.0:
        raise ValueError("a periodic frame needs a non-singular cell")
    return f'Lattice="{" ".join(repr(float(v)) for v in cell.reshape(-1))}" ', " ".join("T" if b else "F" for b in flags)


def format_frame(
    atomic_numbers: Sequence[int], positions: np.ndarray, energy: float, forces: np.ndarray | None = None, tags: dict[str, str] | None = None,
    charge: float | None = None, cell: np.ndarray | None = None, pbc: Sequence[bool] | None = None, charges: np.ndarray | None = None,
) -> str:
    positions = np.asarray(positions, dtype=np.float64)
    n_atoms = len(atomic_numbers)
    if positions.shape != (n_atoms, 3):
        raise ValueError(f"positions must have shape ({n_atoms}, 3), got {positions.shape}")
    properties = "species:S:1:pos:R:3"
    if forces is not None:
        forces = np.asarray(forces, dtype=np.float64)
        if forces.shape != (n_atoms, 3):
            raise ValueError(f"forces must have shape ({n_atoms}, 3), got {forces.shape}")
        properties += f":{FORCES_KEY}:R:3"
    if charges is not None:
        charges = np.asarray(charges, dtype=np.float64)
        if charges.shape != (n_atoms,):
            raise ValueError(f"charges must have shape ({n_atoms},), got {charges.shape}")
        properties += f":{CHARGES_KEY}:R:1"
    # repr() of a Python float round-trips float64 exactly; fixed-point formatting would drop digits on ~1e4 eV totals.
    lattice, pbc_flags = _lattice_and_pbc(cell, pbc)
    header = f'{lattice}Properties={properties} {ENERGY_KEY}={float(energy)!r} pbc="{pbc_flags}"'
    if charge is not None:
        header += f" {CHARGE_KEY}={float(charge)!r}"
    for key, value in (tags or {}).items():
        header += f" {key}={_quote(value)}"
    lines = [str(n_atoms), header]
    for i in range(n_atoms):
        row = f"{_symbol(int(atomic_numbers[i]))} " + " ".join(f"{x:.10f}" for x in positions[i])
        if forces is not None:
            row += " " + " ".join(f"{x:.10f}" for x in forces[i])
        if charges is not None:
            row += f" {charges[i]:.10f}"
        lines.append(row)
    return "\n".join(lines) + "\n"


def write_extxyz(path: str, frames: Iterable[dict]) -> int:
    # frames: dicts with atomic_numbers, positions, energy (eV), optional forces (eV/A), tags, total charge (e), cell (rows = lattice vectors, A), pbc and per-atom reference charges (e). Returns the number written.
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    count = 0
    with open(path, "w") as f:
        for frame in frames:
            f.write(format_frame(frame["atomic_numbers"], frame["positions"], frame["energy"], frame.get("forces"), frame.get("tags"), frame.get("charge"),
                                  frame.get("cell"), frame.get("pbc"), frame.get("charges")))
            count += 1
    return count


def read_extxyz(path: str) -> list:
    from ase.io import read

    return read(path, index=":", format="extxyz")


def frame_charge(atoms) -> float:
    return float(atoms.info.get(CHARGE_KEY, 0.0))


def frame_is_periodic(atoms) -> bool:
    return bool(np.any(atoms.pbc))
