# Every dataset id and model name in the gate specs exists in the experiment registry or the exporters, and every spec has a reference and a comparability entry.
from __future__ import annotations

import re

import yaml

from baselines.evaluation.run_eval import MODELS
from baselines.experiments import registry
from baselines.repro import gate
from baselines.repro.checks import reasons
from baselines.repro.checks.specs import G4_SETS, SPECS

EXPORT_IDS = {"e2a_dimers", "e2c_random_charges", "e2d_nacl", "e2b_sn2", "e2f_water", "e2f_water_rpbe", "e2g_dipeptides", "e2g_dipeptides_crosscheck"}
E1_FAMILIES = {"qm9", "freesolv"}
SOLVATION_RUN_MODELS = {f"solvation_{b}" for b in ("schnet", "painn", "nequip", "allegro", "mace", "equiformer")}


def _registry_dataset_keys() -> set[str]:
    keys = {d.key for e in registry.EXPERIMENTS.values() for d in e.datasets}
    return keys | {s.key for s in registry.E1_SETS}


def _known(dataset_regex: str) -> bool:
    keys = _registry_dataset_keys() | EXPORT_IDS | E1_FAMILIES
    return all(any(re.fullmatch(part, k) for k in keys) for part in dataset_regex.split("|"))


def test_spec_dataset_ids_exist_in_the_registry_or_the_exporters():
    unknown = {rid: sp.dataset for rid, sp in SPECS.items() if sp.dataset != ".*" and not _known(sp.dataset)}
    assert not unknown, unknown


def test_g4_sets_name_registry_keys_and_exporter_ids():
    for regex in G4_SETS.values():
        registry_key, export_id = regex.split("|")
        assert registry_key in _registry_dataset_keys() and export_id in EXPORT_IDS


def test_spec_model_names_are_names_the_evaluators_and_solvation_heads_write():
    known = set(MODELS) | SOLVATION_RUN_MODELS
    unknown = {rid: sp.models for rid, sp in SPECS.items() if not set(sp.models) <= known}
    assert not unknown, unknown


def test_every_spec_has_a_reference_and_a_comparability_entry():
    refs = gate.load_references()
    missing = [rid for rid in SPECS if rid not in refs]
    assert not missing, missing
    unclassified = [rid for rid in SPECS if refs[rid]["comparability"] not in reasons.CLASSES]
    assert not unclassified, unclassified


def test_comparability_entries_are_complete_and_name_real_references():
    with open(reasons.COMPARABILITY) as f:
        data = yaml.safe_load(f)
    refs = gate.load_references()
    assert data["source"] == "proposed"
    for rid, entry in data["entries"].items():
        assert rid in refs, rid
        assert entry["comparability"] in reasons.CLASSES and entry["comparability_note"] and isinstance(entry["caveats"], list), rid


def test_dataset_ids_the_exporters_write_match_the_specs():
    from baselines.repro.checks.specs import specs_for

    assert specs_for("G5")["G5-c10h2-4g-energy"].dataset in {k for k, *_ in registry.KO_SETS}
    rmse = {rid: sp for rid, sp in specs_for("G5").items() if "-rmse-" in rid}
    assert {sp.dataset for sp in rmse.values()} == {d.key for d in registry.E2E_SETS if d.key.startswith("ko_")}


def test_g5_rmse_specs_read_the_evaluator_rmse_keys_and_the_si_values():
    from baselines.repro.checks.specs import specs_for
    from baselines.repro.checks.units import convert, unit_of_key

    refs = gate.load_references()
    si = {"c10": (1.194, 78.00), "ag3": (1.323, 31.69), "nacl": (0.481, 32.78), "aumgo": (0.219, 66.00)}
    for tag, (energy, force) in si.items():
        for quantity, value in (("energy", energy), ("force", force)):
            rid = f"G5-{tag}-4g-rmse-{quantity}"
            sp, ref = specs_for("G5")[rid], refs[rid]
            assert sp.key == ("energy_rmse_meV_per_atom" if quantity == "energy" else "force_rmse_meV_per_A") and sp.charge is None and sp.n_atoms is None
            assert ref["value"] == value and ref["verified"] is True
            assert convert(1.0, unit_of_key(sp.key), ref["unit"]) == 1.0
    assert any(re.fullmatch(SPECS["G3-les-shipped-checkpoints"].dataset, name) for name in ("dimer_CC", "e2a_dimers", "ko_nacl"))
