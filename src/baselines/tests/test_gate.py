# Gate runner: every gate and verdict type, the REFUSED paths, unit conversion, tolerance sources and the exit codes; outside-tolerance cases are in test_gate_deviates.py.
from __future__ import annotations

import json
import math

import pytest
import yaml

from baselines.repro import gate
from baselines.repro.checks import units
from baselines.repro.checks.rules import DEVIATES, FAIL, PASS, REFUSED
from baselines.repro.checks.runs import GateError
from baselines.repro.checks.selftest import PROVENANCE, write_database, write_references, write_run

QM9 = ("schnet", "qm9", "gilmer_110k_10k_rest")
ASPIRIN = ("mace", "rmd17:aspirin", "rmd17_split_0_val50")


def _g1(tmp_path, mae, name="r", provenance=PROVENANCE, **extra):
    return write_run(str(tmp_path), name, *QM9, {"energy_mae_meV": mae}, provenance, **extra)


def _g2(tmp_path, energy, force, name="m"):
    return write_run(str(tmp_path), name, *ASPIRIN, {"energy_mae_meV": energy, "force_mae_meV_per_A": force})


def _cace(tmp_path, name, energy, force=20.0, dataset="dimer_CC"):
    return write_run(str(tmp_path), name, "mace_les", dataset, "fixed_train_test", {"energy_mae_meV_per_atom": energy, "force_mae_meV_per_A": force})


def _rc(tmp_path, name, model, force, energy=3.0, split="random_80_10_10"):
    return write_run(str(tmp_path), name, model, "random_charges", split, {"force_mae_meV_per_A": force, "energy_mae_meV_per_atom": energy})


def _ko(tmp_path, energy_total, force, name="ko"):
    return write_run(str(tmp_path), name, "hdnnp4g", "ko_c10", "random_90_10", {"energy_mae_meV_by_charge": {"+0": energy_total, "+1": 2.0}, "force_mae_meV_per_A": force, "force_mae_meV_per_A_by_charge": {"+0": force, "+1": force}})


def _ko_rmse(tmp_path, dataset, energy, force, name="kr"):
    return write_run(str(tmp_path), name, "hdnnp4g", dataset, "random_90_10", {"energy_rmse_meV_per_atom": energy, "force_rmse_meV_per_A": force})


def _gnn(tmp_path, rmse, name="g", **extra):
    return write_run(str(tmp_path), name, "mace", "freesolv", None, {"rmse_kcal_per_mol": rmse}, split_kind="random", **extra)


def _verdict(*args, **kw):
    return gate.run_gate(*args, **kw)["verdict"]


def test_g1_pass_fail_and_report_contents(tmp_path):
    ok = gate.run_gate("G1", _g1(tmp_path, 14.5))
    assert ok["verdict"] == PASS and ok["exit_code"] == 0
    check = ok["checks"][0]
    assert check["reference_id"] == "G1-schnet-qm9-u0" and check["reference"]["value"] == 14 and check["reference"]["unit"] == "meV"
    assert check["measured"]["value"] == 14.5 and check["measured"]["unit"] == "meV"
    assert check["tolerance"]["source"] == "proposed" and check["tolerance"]["default_used"] and not check["tolerance"]["confirmed"]
    assert ok["runs"]["run"]["git_sha"] == PROVENANCE["git_sha"] and ok["runs"]["run"]["data_checksum"] == PROVENANCE["data_checksum"]
    assert ok["tolerances_unconfirmed"] == ["G1-schnet-qm9-u0"]
    assert _verdict("G1", _g1(tmp_path, 30.0, "bad")) == DEVIATES


def test_g1_painn_entry_is_selected_by_model(tmp_path):
    run = write_run(str(tmp_path), "p", "painn", "qm9", "gilmer_110k_10k_rest", {"energy_mae_meV": 6.2})
    assert gate.run_gate("G1", run)["checks"][0]["reference_id"] == "G1-painn-qm9-u0"


def test_g2_checks_energy_and_force_and_fails_on_either(tmp_path):
    ok = gate.run_gate("G2", _g2(tmp_path, 2.3, 6.8))
    assert ok["verdict"] == PASS and [c["reference_id"] for c in ok["checks"]] == ["G2-mace-rmd17-aspirin-energy", "G2-mace-rmd17-aspirin-force"]
    assert _verdict("G2", _g2(tmp_path, 2.3, 12.0, "bad")) == DEVIATES


def test_g2_nequip_reference_is_verified_and_an_unverified_one_is_refused(tmp_path):
    run = write_run(str(tmp_path), "n", "nequip", ASPIRIN[1], ASPIRIN[2], {"energy_mae_meV": 2.3, "force_mae_meV_per_A": 8.2})
    assert gate.run_gate("G2", run)["verdict"] == PASS
    refs = write_references(str(tmp_path / "unver.yaml"), unverified=("G2-nequip-rmd17-aspirin-energy",))
    result = gate.run_gate("G2", run, references=refs, reference_id="G2-nequip-rmd17-aspirin-energy")
    assert result["verdict"] == REFUSED and result["exit_code"] == 3 and "verified: False" in result["checks"][0]["reasons"][0]


def test_g3_exact_retrain_and_refusals(tmp_path):
    ref = _cace(tmp_path, "ref", 1.0)
    assert _verdict("G3", _cace(tmp_path, "a", 1.0), reference_metrics=ref) == PASS
    failed = gate.run_gate("G3", _cace(tmp_path, "b", 1.0 + 1e-3), reference_metrics=ref)
    assert failed["verdict"] == FAIL and failed["checks"][0]["tolerance"]["source"] == "plan_default"
    assert _verdict("G3", _cace(tmp_path, "c", 1.1), reference_metrics=ref, mode="retrain") == PASS
    assert _verdict("G3", _cace(tmp_path, "d", 1.5), reference_metrics=ref, mode="retrain") == DEVIATES
    assert _verdict("G3", _cace(tmp_path, "e", 1.0), reference_metrics=_cace(tmp_path, "f", 1.0, dataset="dimer_PP")) == REFUSED
    assert _verdict("G3", _cace(tmp_path, "g", 1.0)) == REFUSED


def test_g4_pair_passes_fails_and_refuses(tmp_path):
    sr = _rc(tmp_path, "sr", "mace", 90.0)
    ok = gate.run_gate("G4", _rc(tmp_path, "lr", "mace_rsa", 70.0), sr_run_dir=sr)
    assert ok["verdict"] == PASS and ok["checks"][0]["reference"]["role"] == "context only"
    assert ok["checks"][0]["measured"]["sr_over_lr"] == pytest.approx(90.0 / 70.0)
    assert _verdict("G4", _rc(tmp_path, "lr2", "mace_rsa", 95.0), sr_run_dir=sr) == DEVIATES
    assert _verdict("G4", _rc(tmp_path, "lr3", "mace_rsa", 70.0), sr_run_dir=_rc(tmp_path, "sr2", "mace", 90.0, split="other")) == REFUSED
    assert _verdict("G4", _rc(tmp_path, "lr4", "mace_rsa", 70.0)) == REFUSED


def test_g4_ratio_factor_is_optional_and_enforced_when_given(tmp_path):
    sr, lr = _rc(tmp_path, "sr", "mace", 900.0), _rc(tmp_path, "lr", "mace_rsa", 10.0)
    assert _verdict("G4", lr, sr_run_dir=sr) == PASS
    assert _verdict("G4", lr, sr_run_dir=sr, ratio_factor=2.0) == DEVIATES


def test_g5_references_are_verified_and_an_unverified_one_is_refused(tmp_path):
    run = _ko(tmp_path, 5.4, 33.0)
    unver = write_references(str(tmp_path / "unver.yaml"), unverified=("G5-c10h2-4g-energy",))
    assert _verdict("G5", run, references=unver, reference_id="G5-c10h2-4g-energy") == REFUSED
    refs = write_references(str(tmp_path / "ok.yaml"))
    energy = gate.run_gate("G5", run, references=refs, reference_id="G5-c10h2-4g-energy")["checks"][0]
    assert energy["status"] == PASS and energy["measured"]["value"] == pytest.approx(0.45) and energy["measured"]["unit"] == "meV/atom"
    force = gate.run_gate("G5", run, references=refs, reference_id="G5-c10h2-4g-force")["checks"][0]
    assert force["status"] == PASS and force["measured"]["unit"] == "eV/Angstrom" and force["measured"]["value"] == pytest.approx(0.033)
    assert _verdict("G5", _ko(tmp_path, 5.4, 200.0, "bad"), references=refs, reference_id="G5-c10h2-4g-force") == DEVIATES


def test_g5_rmse_entries_compare_pooled_rmse_per_data_set(tmp_path):
    refs = write_references(str(tmp_path / "ok.yaml"))
    for dataset, tag, energy, force in (("ko_c10", "c10", 1.194, 78.0), ("ko_ag3", "ag3", 1.323, 31.69), ("ko_nacl", "nacl", 0.481, 32.78), ("ko_aumgo", "aumgo", 0.219, 66.0)):
        run = _ko_rmse(tmp_path, dataset, energy * 1.1, force * 0.9, f"r_{tag}")
        e = gate.run_gate("G5", run, references=refs, reference_id=f"G5-{tag}-4g-rmse-energy")["checks"][0]
        f = gate.run_gate("G5", run, references=refs, reference_id=f"G5-{tag}-4g-rmse-force")["checks"][0]
        assert e["status"] == PASS and e["measured"]["unit"] == "meV/atom" and e["measured"]["value"] == pytest.approx(energy * 1.1)
        assert f["status"] == PASS and f["measured"]["unit"] == "meV/Angstrom" and f["measured"]["value"] == pytest.approx(force * 0.9)
    bad = _ko_rmse(tmp_path, "ko_ag3", 1.323, 31.69 * 2, "bad")
    assert _verdict("G5", bad, references=refs, reference_id="G5-ag3-4g-rmse-force") == DEVIATES
    assert _verdict("G5", bad, references=refs, reference_id="G5-nacl-4g-rmse-force") == REFUSED
    assert [c["status"] for c in gate.run_gate("G5", bad, references=refs)["checks"]] == [PASS, DEVIATES]


def test_g5_rmse_entry_refuses_a_run_without_the_rmse_key(tmp_path):
    refs = write_references(str(tmp_path / "ok.yaml"))
    mae_only = write_run(str(tmp_path), "m", "hdnnp4g", "ko_ag3", "random_90_10", {"energy_mae_meV_per_atom": 1.0, "force_mae_meV_per_A": 30.0})
    check = gate.run_gate("G5", mae_only, references=refs, reference_id="G5-ag3-4g-rmse-energy")["checks"][0]
    assert check["status"] == REFUSED and "energy_rmse_meV_per_atom" in check["reasons"][0]


def test_g6_gaff_recomputed_and_gnn_band(tmp_path):
    db = write_database(str(tmp_path / "database.txt"))
    result = gate.run_gate("G6", None, freesolv_file=db, reference_id="G6-gaff-recomputed")
    assert result["verdict"] == PASS and result["checks"][0]["recomputed"]["n_structures"] == 642
    assert result["checks"][0]["recomputed"]["gaff_mae_kcal_per_mol"] == pytest.approx(0.4, abs=0.01)
    assert _verdict("G6", None, freesolv_file=write_database(str(tmp_path / "s.txt"), 5), reference_id="G6-gaff-recomputed") == REFUSED
    refs = write_references(str(tmp_path / "ok.yaml"))
    band = dict(references=refs, reference_id="G6-gnn-moleculenet-random")
    assert _verdict("G6", _gnn(tmp_path, 1.2), **band) == PASS
    assert _verdict("G6", _gnn(tmp_path, 4.0, "hi"), **band) == DEVIATES
    unver = write_references(str(tmp_path / "unver.yaml"), unverified=("G6-gnn-moleculenet-random",))
    assert _verdict("G6", _gnn(tmp_path, 1.2, "u"), references=unver, reference_id="G6-gnn-moleculenet-random") == REFUSED


def test_g6_gaff_run_numbers_are_compared_with_the_recomputation(tmp_path):
    from baselines.evaluation.gaff_column import gaff_column_metrics
    from baselines.repro.checks.selftest import _loader

    db = write_database(str(tmp_path / "database.txt"))
    rows, split = _loader("random", 0, db)
    true = gaff_column_metrics(rows, list(split.test))
    kw = dict(freesolv_file=db, reference_id="G6-gaff-recomputed", loader=_loader)
    assert _verdict("G6", _gnn(tmp_path, 1.0, "ok", gaff_column_test=true), **kw) == PASS
    assert _verdict("G6", _gnn(tmp_path, 1.0, "no"), **kw) == REFUSED
    assert _verdict("G6", _gnn(tmp_path, 1.0, "bad", gaff_column_test={**true, "gaff_mae_meV": true["gaff_mae_meV"] * 1.001}), **kw) == FAIL


def test_g7_no_regression_with_relative_threshold(tmp_path):
    base = write_run(str(tmp_path), "base", *ASPIRIN, {"energy_mae_meV": 10.0, "force_mae_meV_per_A": 20.0}, None)
    assert _verdict("G7", _g2(tmp_path, 9.0, 20.2), baseline_metrics=base) == PASS
    failed = gate.run_gate("G7", _g2(tmp_path, 10.0, 22.0, "w"), baseline_metrics=base)
    assert failed["verdict"] == FAIL and "force_mae_meV_per_A" in failed["checks"][0]["reasons"][0]
    assert _verdict("G7", _g1(tmp_path, 14.0, "q"), baseline_metrics=base) == REFUSED
    assert _verdict("G7", _g2(tmp_path, 10.0, 20.0, "n")) == REFUSED


def test_refusal_unverified_dirty_missing_provenance_nonfinite_and_mismatch(tmp_path):
    dirty = gate.run_gate("G1", _g1(tmp_path, 14.0, "d", provenance={**PROVENANCE, "git_dirty": True}))
    assert dirty["verdict"] == REFUSED and "git_dirty" in dirty["reasons"][0] and dirty["checks"] == []
    allowed = gate.run_gate("G1", _g1(tmp_path, 14.0, "d2", provenance={**PROVENANCE, "git_dirty": True}), allow_dirty=True)
    assert allowed["verdict"] == PASS and any("allowed" in w for w in allowed["warnings"])
    assert "no provenance block" in gate.run_gate("G1", _g1(tmp_path, 14.0, "n", provenance=None))["reasons"][0]
    assert "git_dirty is unknown" in gate.run_gate("G1", _g1(tmp_path, 14.0, "u", provenance={**PROVENANCE, "git_dirty": None}))["reasons"][0]
    assert "non-finite" in gate.run_gate("G1", _g1(tmp_path, math.nan, "nan"))["reasons"][0]
    assert "non-finite" in gate.run_gate("G1", _g1(tmp_path, math.inf, "inf"))["reasons"][0]
    wrong = write_run(str(tmp_path), "w", "schnet", "rmd17:aspirin", "rmd17_split_0_val50", {"energy_mae_meV": 14.0})
    assert gate.run_gate("G1", wrong)["verdict"] == REFUSED
    assert "does not match" in gate.run_gate("G1", wrong, reference_id="G1-schnet-qm9-u0")["checks"][0]["reasons"][0]
    assert gate.run_gate("G1", _g1(tmp_path, 14.0, "m"), reference_id="G1-painn-qm9-u0")["verdict"] == REFUSED
    fraction = {"train_fraction": 0.5, "seed": 0, "n_train": 5, "n_train_source": 10}
    cut = _g1(tmp_path, 14.0, "tf", provenance={**PROVENANCE, "config": {"train_fraction": fraction}})
    assert "train-fraction" in gate.run_gate("G1", cut)["reasons"][0]
    assert _verdict("G1", _g1(tmp_path, 14.0, "dg", provenance={**PROVENANCE, "image_digest": None}), require_image_digest=True) == REFUSED
    assert _verdict("G1", _g1(tmp_path, 14.0, "dgu", provenance={**PROVENANCE, "image_digest": "UNVERIFIED-BUILD"}), require_image_digest=True) == REFUSED


def test_unit_conversion_and_loud_failure_on_a_mismatch(tmp_path):
    assert units.convert(1.0, "kcal/mol", "meV") == pytest.approx(43.3641, rel=1e-5)
    assert units.convert(0.032, "eV/Angstrom", "meV/A") == pytest.approx(32.0)
    assert units.convert(12.0, "meV", "meV/atom", n_atoms=12) == pytest.approx(1.0)
    for src, dst in (("meV", "meV/atom"), ("meV/A", "meV"), ("meV/A", "meV/atom"), ("furlong", "meV")):
        with pytest.raises(units.UnitError):
            units.convert(1.0, src, dst)
    with open(gate.REFERENCES) as f:
        data = yaml.safe_load(f)
    data["gates"]["G2"]["references"][1]["unit"] = "meV/atom"
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(data))
    run = _g2(tmp_path, 2.3, 6.8)
    with pytest.raises(units.UnitError):
        gate.run_gate("G2", run, references=str(bad))
    assert gate.main(["G2", "--run-dir", run, "--references", str(bad)]) == 2
    assert json.load(open(f"{run}/gate_G2.json"))["verdict"] == "ERROR"


def test_tolerance_overrides_and_strict_mode(tmp_path):
    run = _g1(tmp_path, 14.5)
    tol = tmp_path / "tol.json"
    tol.write_text(json.dumps({"G1-schnet-qm9-u0": {"kind": "abs", "value": 0.1}}))
    result = gate.run_gate("G1", run, tolerances_file=str(tol))
    assert result["verdict"] == DEVIATES and result["checks"][0]["tolerance"]["source"] == "user" and result["checks"][0]["tolerance"]["confirmed"]
    assert result["tolerances_unconfirmed"] == []
    assert gate.run_gate("G1", run, require_confirmed=True)["verdict"] == REFUSED
    assert gate.run_gate("G1", run, require_confirmed=True, tolerances_file=str(tol))["verdict"] == DEVIATES


def test_reference_file_tolerance_field_wins_over_defaults(tmp_path):
    with open(gate.REFERENCES) as f:
        data = yaml.safe_load(f)
    data["gates"]["G1"]["references"][0]["tolerance"] = {"kind": "abs", "value": 0.2, "source": "references.yaml"}
    path = tmp_path / "refs.yaml"
    path.write_text(yaml.safe_dump(data))
    check = gate.run_gate("G1", _g1(tmp_path, 14.5), references=str(path))["checks"][0]
    assert check["status"] == DEVIATES and check["tolerance"]["confirmed"]


def test_cli_writes_json_and_markdown_and_returns_the_exit_code(tmp_path, capsys):
    run, out = _g1(tmp_path, 14.2), tmp_path / "report.json"
    assert gate.main(["G1", "--run-dir", run, "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["verdict"] == PASS and "G1-schnet-qm9-u0" in (tmp_path / "report.md").read_text()
    assert gate.main(["G1", "--run-dir", _g1(tmp_path, 40.0, "x"), "--out", str(out)]) == 4
    assert gate.main(["G1", "--run-dir", _g1(tmp_path, 14.0, "y", provenance=None), "--out", str(out)]) == 3
    assert json.loads(out.read_text())["verdict"] == REFUSED
    assert gate.main(["G1", "--run-dir", str(tmp_path / "missing"), "--out", str(out)]) == 2
    assert "ERROR" in capsys.readouterr().err


def test_missing_gate_inputs_are_errors():
    with pytest.raises(GateError):
        gate.run_gate("G1", None)
    with pytest.raises(GateError):
        gate.run_gate("G9", "x")
