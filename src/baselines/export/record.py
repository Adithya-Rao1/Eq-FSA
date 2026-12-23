"""split.json bookkeeping shared by export_splits and longrange_export."""
from __future__ import annotations

import hashlib

import numpy as np

HASH_BLOCK = 1 << 20


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(HASH_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def new_seen() -> dict:
    return {"elements": set(), "compositions": set(), "charges": set(), "periodic": False}


def track(seen: dict, frame: dict) -> None:
    numbers = sorted(int(z) for z in frame["atomic_numbers"])
    seen["elements"].update(numbers)
    seen["compositions"].add(tuple(numbers))
    if frame.get("charge") is not None:
        seen["charges"].add(float(frame["charge"]))
    if frame.get("pbc") is not None and np.any(frame["pbc"]):
        seen["periodic"] = True


def finish_record(record: dict, seen: dict) -> dict:
    from ase.data import chemical_symbols

    record["atomic_numbers"] = sorted(seen["elements"])
    record["species"] = [chemical_symbols[z] for z in record["atomic_numbers"]]
    record["fixed_composition"] = len(seen["compositions"]) <= 1
    record["periodic"] = seen["periodic"]
    if seen["charges"]:
        record["charge_states"] = sorted(seen["charges"])
    return record
