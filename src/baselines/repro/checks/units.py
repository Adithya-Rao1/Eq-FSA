"""Unit strings of references.yaml and the metrics files, and exact conversion between them; anything that cannot be converted raises."""
from __future__ import annotations

import re

from baselines.config.units import KCAL_PER_MOL_TO_EV

MEV_PER_UNIT = {"meV": 1.0, "eV": 1000.0, "kcal/mol": KCAL_PER_MOL_TO_EV * 1000.0}
PER_ALIASES = {"atom": "atom", "Angstrom": "A", "A": "A"}
UNIT_RE = re.compile(r"^(meV|eV|kcal/mol)(?:/(atom|Angstrom|A))?$")
KEY_SUFFIXES = (("_meV_per_atom", "meV/atom"), ("_meV_per_A", "meV/A"), ("_meV", "meV"), ("_kcal_per_mol", "kcal/mol"))


class UnitError(ValueError):
    pass


def parse_unit(unit: str) -> tuple[float, str]:
    """(meV per unit, denominator in {'', 'atom', 'A'})."""
    m = UNIT_RE.match(unit.strip())
    if not m:
        raise UnitError(f"unit {unit!r} is not one of meV, eV, kcal/mol, optionally per atom or per Angstrom")
    return MEV_PER_UNIT[m[1]], PER_ALIASES.get(m[2], "")


def unit_of_key(key: str) -> str:
    for suffix, unit in KEY_SUFFIXES:
        if key.endswith(suffix):
            return unit
    raise UnitError(f"cannot read the unit of metric key {key!r}")


def convert(value: float, src: str, dst: str, n_atoms: int | None = None) -> float:
    """Total and per-atom energies convert only when `n_atoms` is given; a force never converts to an energy."""
    s_scale, s_per = parse_unit(src)
    d_scale, d_per = parse_unit(dst)
    out = value * s_scale / d_scale
    if s_per == d_per:
        return out
    if {s_per, d_per} == {"", "atom"}:
        if not n_atoms:
            raise UnitError(f"cannot convert {src} to {dst} without a fixed atom count")
        return out / n_atoms if d_per == "atom" else out * n_atoms
    raise UnitError(f"cannot convert {src} to {dst}")
