# DEVIATES verdict: exit code 4, possible_reasons, comparability classes, suspiciously_better, blocks_production, the G4 run-dir layouts and the checks that stay FAIL.
from __future__ import annotations

import json

import pytest
import yaml

from baselines.repro import gate
from baselines.repro.checks import reasons, report
from baselines.repro.checks.rules import DEVIATES, FAIL, PASS, REFUSED
from baselines.repro.checks.runs import GateError
from baselines.repro.checks.selftest import PROVENANCE, write_database, write_references, write_run

ASPIRIN = ("mace", "rmd17:aspirin", "rmd17_split_0_val50")


def _g1(tmp_path, mae, name="r"):
    return write_run(str(tmp_path), name, "schnet", "qm9", "gilmer_110k_10k_rest", {"energy_mae_meV": mae})


def _ko(tmp_path, energy_total, force, name="ko"):
    return write_run(str(tmp_path), name, "hdnnp4g", "ko_c10", "random_90_10", {"energy_mae_meV_by_charge": {"+0": energy_total, "+1": 2.0}, "force_mae_meV_per_A": force, "force_mae_meV_per_A_by_charge": {"+0": force, "+1": force}})


def _rc(root, name, model, force, dataset="random_charges"):
    return write_run(str(root), name, model, dataset, "random_80_10_10", {"force_mae_meV_per_A": force, "energy_mae_meV_per_atom": 3.0})


def test_deviates_report_carries_numbers_reasons_and_does_not_block(tmp_path):
    result = gate.run_gate("G1", _g1(tmp_path, 30.0))
    check = result["checks"][0]
    assert result["verdict"] == DEVIATES and result["exit_code"] == 4 and result["blocks_production"] is False
    assert check["status"] == DEVIATES and check["blocks_production"] is False
    assert check["direction"] == "worse" and check["ratio"] == pytest.approx(30.0 / 14) and check["deviation"]["abs"] == pytest.approx(16.0)
    assert check["suspiciously_better"] is False and check["comparability"] == "comparable"
    assert check["possible_reasons"] and result["possible_reasons"] == check["possible_reasons"]
    assert any("training recipe" in r for r in check["possible_reasons"]) and any("training budget" in r for r in check["possible_reasons"])
    assert "never removes a model/dataset pair" in result["deviation_policy"]


def test_much_better_than_the_reference_is_flagged_as_suspicious(tmp_path):
    result = gate.run_gate("G1", _g1(tmp_path, 3.0))
    check = result["checks"][0]
    assert check["status"] == DEVIATES and check["direction"] == "better" and check["suspiciously_better"] is True
    assert "leakage" in check["possible_reasons"][0] and result["suspiciously_better"] == ["G1-schnet-qm9-u0"]
    mild = gate.run_gate("G1", _g1(tmp_path, 9.0, "mild"))["checks"][0]
    assert mild["direction"] == "better" and mild["suspiciously_better"] is False


def test_each_comparability_class_is_reported(tmp_path):
    refs = write_references(str(tmp_path / "ok.yaml"))
    by_class = {
        "comparable": gate.run_gate("G1", _g1(tmp_path, 30.0)),
        "partly_comparable": gate.run_gate("G2", write_run(str(tmp_path), "m", *ASPIRIN, {"energy_mae_meV": 2.3, "force_mae_meV_per_A": 12.0})),
        "apples_to_oranges": gate.run_gate("G5", _ko(tmp_path, 5.4, 200.0), references=refs, reference_id="G5-c10h2-4g-force"),
    }
    for cls, result in by_class.items():
        check = [c for c in result["checks"] if c["status"] == DEVIATES][0]
        assert result["verdict"] == DEVIATES and check["comparability"] == cls and check["comparability_note"]
    assert "apples-to-oranges" in by_class["apples_to_oranges"]["possible_reasons"][0]
    assert "DFT-optimized" in " ".join(by_class["apples_to_oranges"]["possible_reasons"])


def test_g5_rmse_entries_are_partly_comparable_and_say_what_differs(tmp_path):
    refs = write_references(str(tmp_path / "ok.yaml"))
    run = write_run(str(tmp_path), "kr", "hdnnp4g", "ko_nacl", "random_90_10", {"energy_rmse_meV_per_atom": 0.48, "force_rmse_meV_per_A": 150.0})
    result = gate.run_gate("G5", run, references=refs, reference_id="G5-nacl-4g-rmse-force")
    check = result["checks"][0]
    assert result["verdict"] == DEVIATES and check["comparability"] == "partly_comparable" and result["blocks_production"] is False
    text = " ".join(check["possible_reasons"])
    assert "unpublished hyperparameters" in text and "split" in text


def test_custom_comparability_file_and_unclassified_fallback(tmp_path):
    custom = tmp_path / "c.yaml"
    custom.write_text(yaml.safe_dump({"entries": {"G1-schnet-qm9-u0": {"comparability": "apples_to_oranges", "comparability_note": "n", "caveats": ["my caveat"]}}}))
    check = gate.run_gate("G1", _g1(tmp_path, 30.0), comparability=str(custom))["checks"][0]
    assert check["comparability"] == "apples_to_oranges" and "my caveat" in check["possible_reasons"]
    empty = tmp_path / "e.yaml"
    empty.write_text(yaml.safe_dump({"entries": {}}))
    assert gate.run_gate("G1", _g1(tmp_path, 30.0, "u"), comparability=str(empty))["checks"][0]["comparability"] == "unclassified"


def test_g4_deviates_when_lr_does_not_beat_sr_and_ratio_miss_direction_is_reported(tmp_path):
    sr = _rc(tmp_path, "sr", "mace", 90.0)
    miss = gate.run_gate("G4", _rc(tmp_path, "lr", "mace_rsa", 95.0), sr_run_dir=sr)
    check = miss["checks"][0]
    assert miss["verdict"] == DEVIATES and check["direction"] == "worse" and check["ratio"] == pytest.approx(95.0 / 90.0) and miss["blocks_production"] is False
    sr2, lr2 = _rc(tmp_path, "sr2", "mace", 900.0), _rc(tmp_path, "lr2", "mace_rsa", 10.0)
    ratio = gate.run_gate("G4", lr2, sr_run_dir=sr2, ratio_factor=2.0)["checks"][0]
    assert ratio["status"] == DEVIATES and ratio["direction"] == "better" and ratio["suspiciously_better"] is True


def test_g4_run_dir_with_lr_and_sr_subfolders_and_explicit_sr_dir(tmp_path):
    _rc(tmp_path, "pair/lr", "mace_rsa", 70.0)
    _rc(tmp_path, "pair/sr", "mace", 90.0)
    assert gate.run_gate("G4", str(tmp_path / "pair"))["verdict"] == PASS
    assert gate.run_gate("G4", str(tmp_path / "pair" / "lr"), sr_run_dir=str(tmp_path / "pair" / "sr"))["verdict"] == PASS
    assert gate.run_gate("G4", str(tmp_path / "pair"), sr_run_dir=str(tmp_path / "pair" / "sr"))["verdict"] == PASS
    out = tmp_path / "pair" / "report.json"
    assert gate.main(["G4", "--run-dir", str(tmp_path / "pair"), "--out", str(out)]) == 0 and json.loads(out.read_text())["verdict"] == PASS
    assert gate.main(["G4", "--run-dir", str(tmp_path / "pair" / "lr"), "--sr-run-dir", str(tmp_path / "pair" / "sr"), "--out", str(out)]) == 0
    _rc(tmp_path, "half/lr", "mace_rsa", 70.0)
    with pytest.raises(GateError):
        gate.run_gate("G4", str(tmp_path / "half"))
    assert gate.main(["G4", "--run-dir", str(tmp_path / "half"), "--out", str(out)]) == 2


def test_g4_accepts_the_dataset_ids_the_exporters_write(tmp_path):
    _rc(tmp_path, "nacl/lr", "mace_rsa", 70.0, "e2d_nacl")
    _rc(tmp_path, "nacl/sr", "mace", 90.0, "e2d_nacl")
    assert gate.run_gate("G4", str(tmp_path / "nacl"))["verdict"] == PASS
    _rc(tmp_path, "rc/lr", "mace_rsa", 70.0, "e2c_random_charges")
    _rc(tmp_path, "rc/sr", "mace", 90.0, "e2c_random_charges")
    assert gate.run_gate("G4", str(tmp_path / "rc"))["verdict"] == PASS


def test_same_computation_checks_stay_fail_and_block(tmp_path):
    cace = lambda n, e: write_run(str(tmp_path), n, "mace_les", "e2a_dimers", "e2a_dimers", {"energy_mae_meV_per_atom": e, "force_mae_meV_per_A": 20.0})  # noqa: E731
    result = gate.run_gate("G3", cace("a", 1.001), reference_metrics=cace("ref", 1.0))
    assert result["verdict"] == FAIL and result["exit_code"] == 1 and result["blocks_production"] is True and not result["possible_reasons"]
    db = write_database(str(tmp_path / "database.txt"))
    base = write_run(str(tmp_path), "b", *ASPIRIN, {"energy_mae_meV": 10.0, "force_mae_meV_per_A": 20.0}, None)
    worse = write_run(str(tmp_path), "w", *ASPIRIN, {"energy_mae_meV": 10.0, "force_mae_meV_per_A": 25.0})
    regress = gate.run_gate("G7", worse, baseline_metrics=base)
    assert regress["verdict"] == FAIL and regress["blocks_production"] is True
    assert gate.run_gate("G6", None, freesolv_file=db, reference_id="G6-gaff-recomputed")["verdict"] == PASS


def test_unverified_reference_refuses_with_exit_3_but_does_not_block(tmp_path):
    unver = write_references(str(tmp_path / "unver.yaml"), unverified=("G5-c10h2-4g-energy",))
    result = gate.run_gate("G5", _ko(tmp_path, 5.4, 33.0), references=unver, reference_id="G5-c10h2-4g-energy")
    assert result["verdict"] == REFUSED and result["exit_code"] == 3 and result["blocks_production"] is False
    check = result["checks"][0]
    assert check["blocks_production"] is False and check["refusal_kind"] == "reference_unverified" and "reference unverified: comparison skipped" in check["reasons"]


def test_integrity_refusals_block(tmp_path):
    dirty = write_run(str(tmp_path), "d", "schnet", "qm9", "gilmer_110k_10k_rest", {"energy_mae_meV": 14.0}, {**PROVENANCE, "git_dirty": True})
    assert gate.run_gate("G1", dirty)["blocks_production"] is True
    wrong = write_run(str(tmp_path), "w", "schnet", "rmd17:aspirin", "rmd17_split_0_val50", {"energy_mae_meV": 14.0})
    result = gate.run_gate("G1", wrong, reference_id="G1-schnet-qm9-u0")
    assert result["verdict"] == REFUSED and result["blocks_production"] is True
    missing = write_run(str(tmp_path), "m", "schnet", "qm9", "gilmer_110k_10k_rest", {"energy_mae_meV_per_atom": 1.0})
    assert gate.run_gate("G1", missing)["blocks_production"] is True


def test_unconfirmed_tolerance_refusal_does_not_block(tmp_path):
    result = gate.run_gate("G1", _g1(tmp_path, 30.0), require_confirmed=True)
    assert result["verdict"] == REFUSED and result["blocks_production"] is False and result["checks"][0]["refusal_kind"] == "tolerance_unconfirmed"


def test_a_fail_is_not_hidden_by_an_unverified_refusal():
    checks = [{"status": REFUSED, "refusal_kind": "reference_unverified", "reasons": []}, {"status": FAIL, "reasons": []}]
    assert report.overall(checks, []) == FAIL


def test_deviation_description_directions():
    refs = [{"comparability": "comparable", "comparability_note": "n", "caveats": ["c"]}]
    worse = reasons.describe(refs, "G1", 20.0, 10.0)
    better = reasons.describe(refs, "G1", 2.0, 10.0)
    assert worse["direction"] == "worse" and not worse["suspiciously_better"] and better["suspiciously_better"] and "c" in worse["possible_reasons"]
    assert reasons.describe(refs, "G1", 6.0, 10.0)["suspiciously_better"] is False
    assert reasons.describe(refs, "G1", 1.0, 0.0)["ratio"] is None
