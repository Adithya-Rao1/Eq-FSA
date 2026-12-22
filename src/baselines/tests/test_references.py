# Tests for src/baselines/repro/references.yaml: every gate and license entry has its required fields.
from __future__ import annotations

from pathlib import Path

import yaml

REFERENCES = Path(__file__).resolve().parents[1] / "repro" / "references.yaml"
GATES = ["G1", "G2", "G3", "G4", "G5", "G6"]
REFERENCE_FIELDS = ("id", "value", "unit", "source", "verified", "notes")
SOURCE_FIELDS = ("paper", "table", "link")
LICENSE_FIELDS = ("kind", "license", "source_url", "verified", "notes")
LICENSED_SOURCES = [
    "cace-lr-fit", "LES", "CACE", "RSA repo", "SN2 Zenodo", "FreeSolv", "Solv@TUM", "SPICE", "QM9",
    "MD22", "rMD17", "ANI-1x", "torch-pme", "featomic", "metatrain", "openCOSMO-RS",
]


def missing_fields(data: dict) -> list[str]:
    problems = []
    for gate in GATES:
        refs = data.get("gates", {}).get(gate, {}).get("references")
        if not refs:
            problems.append(f"{gate}: no references")
            continue
        for ref in refs:
            rid = ref.get("id", f"{gate}:?")
            problems += [f"{rid}: missing {f}" for f in REFERENCE_FIELDS if f not in ref]
            if "value" in ref and ref["value"] is None and "value_kind" not in ref:
                problems.append(f"{rid}: null value needs value_kind")
            if "verified" in ref and not isinstance(ref["verified"], bool):
                problems.append(f"{rid}: verified must be a bool")
            if "unit" in ref and not ref["unit"]:
                problems.append(f"{rid}: empty unit")
            source = ref.get("source")
            if isinstance(source, dict):
                problems += [f"{rid}: source missing {f}" for f in SOURCE_FIELDS if not source.get(f)]
            if ref.get("verified") is False and not ref.get("notes"):
                problems.append(f"{rid}: unverified entry needs a reason in notes")
    for name, entry in data.get("licenses", {}).items():
        problems += [f"license {name}: missing {f}" for f in LICENSE_FIELDS if f not in entry]
        if "verified" in entry and not isinstance(entry["verified"], bool):
            problems.append(f"license {name}: verified must be a bool")
    problems += [f"license {n}: absent" for n in LICENSED_SOURCES if n not in data.get("licenses", {})]
    return problems


def test_references_file_is_complete():
    data = yaml.safe_load(REFERENCES.read_text())
    assert missing_fields(data) == []


def test_checker_flags_missing_fields():
    data = yaml.safe_load(REFERENCES.read_text())
    del data["gates"]["G1"]["references"][0]["unit"]
    del data["licenses"]["QM9"]["source_url"]
    data["gates"]["G2"]["references"][0]["value"] = None
    problems = missing_fields(data)
    assert any("missing unit" in p for p in problems)
    assert any("QM9" in p and "source_url" in p for p in problems)
    assert any("null value" in p for p in problems)


if __name__ == "__main__":
    test_references_file_is_complete()
    test_checker_flags_missing_fields()
    print("ok")
