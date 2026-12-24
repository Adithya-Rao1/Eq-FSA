"""Self-check of the gate runner: every gate type on synthetic files with a known verdict and exit code; exit 0 only if all match."""
from __future__ import annotations

import json
import math
import os
import tempfile

import yaml

from baselines.datasets import freesolv_splits
from baselines.repro import gate
from baselines.repro.checks.report import EXIT_CODES
from baselines.repro.checks.rules import DEVIATES, FAIL, PASS, REFUSED

PROVENANCE = {"git_sha": "0" * 40, "git_dirty": False, "image_digest": "sha256:selftest", "data_checksum": "1" * 64, "config": {}}


def write_run(root: str, name: str, model: str, dataset: str, split: str, test: dict, provenance: dict | None = PROVENANCE, **extra) -> str:
    path = os.path.join(root, name)
    os.makedirs(path, exist_ok=True)
    data = {"model": model, "dataset": dataset, "split": split, "seed": 0, "test": test, **extra}
    if provenance is not None:
        data["provenance"] = provenance
    with open(os.path.join(path, "metrics.json"), "w") as f:
        json.dump(data, f, allow_nan=True)
    return path


def write_references(path: str, verified: tuple = (), unverified: tuple = ()) -> str:
    """The real references.yaml with the listed entry ids marked verified or unverified."""
    with open(gate.REFERENCES) as f:
        data = yaml.safe_load(f)
    for block in data["gates"].values():
        for ref in block["references"]:
            if ref["id"] in verified:
                ref["verified"] = True
            if ref["id"] in unverified:
                ref["verified"] = False
    with open(path, "w") as f:
        yaml.safe_dump(data, f)
    return path


def write_database(path: str, n: int = 642) -> str:
    with open(path, "w") as f:
        f.write("# synthetic FreeSolv-format file\n")
        for i in range(n):
            exp, calc = -1.0 - 0.01 * i, -1.0 - 0.01 * i + (0.5 if i % 2 else -0.3)
            f.write(f"mobley_{i}; C; name; {exp}; 0.6; {calc}; 0.1; ref; ref; note\n")
    return path


def _loader(kind: str, seed: int, path: str):
    from baselines.repro.checks.gaff import read_database

    rows = read_database(path)
    return rows, freesolv_splits.random_split(len(rows), seed)


def _cases(root: str) -> list[tuple]:
    mk = lambda *a, **k: write_run(root, f"r{len(os.listdir(root))}", *a, **k)  # noqa: E731
    ok_refs = write_references(os.path.join(root, "ok.yaml"))
    unver = write_references(os.path.join(root, "unverified.yaml"), unverified=("G2-nequip-rmd17-aspirin-energy", "G5-c10h2-4g-energy", "G5-nacl-4g-rmse-energy", "G6-gnn-moleculenet-random"))
    qm9 = lambda e: mk("schnet", "qm9", "gilmer_110k_10k_rest", {"n_structures": 10, "energy_mae_meV": e})  # noqa: E731
    mace = lambda e, f, p=PROVENANCE: mk("mace", "rmd17:aspirin", "rmd17_split_0_val50", {"energy_mae_meV": e, "force_mae_meV_per_A": f}, p)  # noqa: E731
    les = lambda m, f: mk(m, "random_charges", "random_80_10_10", {"force_mae_meV_per_A": f, "energy_mae_meV_per_atom": 3.0})  # noqa: E731
    cace = lambda e: mk("mace_les", "dimer_CC", "fixed_train_test", {"energy_mae_meV_per_atom": e, "force_mae_meV_per_A": 20.0})  # noqa: E731
    ko = lambda e, f: mk("hdnnp4g", "ko_c10", "random_90_10", {"energy_mae_meV_by_charge": {"+0": e, "+1": 2.0}, "force_mae_meV_per_A": f, "force_mae_meV_per_A_by_charge": {"+0": f, "+1": f}})  # noqa: E731
    ko_rmse = lambda d, e, f: mk("hdnnp4g", d, "random_90_10", {"energy_rmse_meV_per_atom": e, "force_rmse_meV_per_A": f})  # noqa: E731
    gnn = lambda r, tamper=False: mk("mace", "freesolv", None, {"rmse_kcal_per_mol": r}, split_kind="random", gaff_column_test=_stored(root, tamper))  # noqa: E731
    db = write_database(os.path.join(root, "database.txt"))
    short = write_database(os.path.join(root, "short.txt"), 10)
    base = mk("mace", "rmd17:aspirin", "rmd17_split_0_val50", {"energy_mae_meV": 10.0, "force_mae_meV_per_A": 20.0}, None)
    dirty = {**PROVENANCE, "git_dirty": True}

    def g4dir(lr_force, sr_force):
        write_run(root, f"g4_{lr_force}/lr", "mace_rsa", "random_charges", "random_80_10_10", {"force_mae_meV_per_A": lr_force, "energy_mae_meV_per_atom": 3.0})
        write_run(root, f"g4_{lr_force}/sr", "mace", "random_charges", "random_80_10_10", {"force_mae_meV_per_A": sr_force, "energy_mae_meV_per_atom": 3.0})
        return os.path.join(root, f"g4_{lr_force}")

    g = lambda name, gate_id, expect, **kw: (name, gate_id, expect, kw)  # noqa: E731
    return [
        g("G1 within tolerance", "G1", PASS, run_dir=qm9(14.5)),
        g("G1 outside tolerance", "G1", DEVIATES + ":comparability=comparable suspiciously_better=False blocks=False", run_dir=qm9(30.0)),
        g("G1 much better than the paper", "G1", DEVIATES + ":comparability=comparable suspiciously_better=True blocks=False", run_dir=qm9(3.0)),
        g("G1 dirty git tree", "G1", REFUSED + ":git_dirty", run_dir=mk("schnet", "qm9", "gilmer_110k_10k_rest", {"energy_mae_meV": 14.0}, dirty)),
        g("G2 within tolerance", "G2", PASS, run_dir=mace(2.3, 6.8)),
        g("G2 outside tolerance", "G2", DEVIATES + ":comparability=partly_comparable suspiciously_better=False", run_dir=mace(2.3, 12.0)),
        g("G2 NequIP within tolerance", "G2", PASS, run_dir=mk("nequip", "rmd17:aspirin", "rmd17_split_0_val50", {"energy_mae_meV": 2.3, "force_mae_meV_per_A": 8.2}), reference_id="G2-nequip-rmd17-aspirin-energy"),
        g("G2 unverified reference", "G2", REFUSED + ":reference unverified: comparison skipped", run_dir=mk("nequip", "rmd17:aspirin", "rmd17_split_0_val50", {"energy_mae_meV": 2.3, "force_mae_meV_per_A": 8.2}), references=unver, reference_id="G2-nequip-rmd17-aspirin-energy"),
        g("G3 evaluation matches", "G3", PASS, run_dir=cace(1.0), reference_metrics=cace(1.0)),
        g("G3 evaluation differs", "G3", FAIL, run_dir=cace(1.0), reference_metrics=cace(1.2)),
        g("G3 dataset mismatch", "G3", REFUSED + ":dataset", run_dir=cace(1.0), reference_metrics=mk("mace_les", "dimer_PP", "fixed_train_test", {"energy_mae_meV_per_atom": 1.0, "force_mae_meV_per_A": 20.0})),
        g("G3 retrain within tolerance", "G3", PASS, run_dir=cace(1.1), reference_metrics=cace(1.0), mode="retrain"),
        g("G3 retrain outside tolerance", "G3", DEVIATES + ":blocks=False", run_dir=cace(1.5), reference_metrics=cace(1.0), mode="retrain"),
        g("G4 LR beats SR", "G4", PASS, run_dir=les("mace_rsa", 70.0), sr_run_dir=les("mace", 90.0)),
        g("G4 folder with lr and sr", "G4", PASS, run_dir=g4dir(70.0, 90.0)),
        g("G4 LR does not beat SR", "G4", DEVIATES + ":blocks=False", run_dir=les("mace_rsa", 95.0), sr_run_dir=les("mace", 90.0)),
        g("G4 non-finite metric", "G4", REFUSED + ":non-finite", run_dir=les("mace_rsa", math.nan), sr_run_dir=les("mace", 90.0)),
        g("G5 within tolerance", "G5", PASS, run_dir=ko(5.4, 33.0), references=ok_refs, reference_id="G5-c10h2-4g-energy"),
        g("G5 outside tolerance", "G5", DEVIATES + ":comparability=apples_to_oranges suspiciously_better=False", run_dir=ko(5.4, 200.0), references=ok_refs, reference_id="G5-c10h2-4g-force"),
        g("G5 unverified reference", "G5", REFUSED + ":reference unverified: comparison skipped", run_dir=ko(5.4, 33.0), references=unver, reference_id="G5-c10h2-4g-energy"),
        g("G5 RMSE within tolerance", "G5", PASS, run_dir=ko_rmse("ko_ag3", 1.4, 33.0), references=ok_refs, reference_id="G5-ag3-4g-rmse-energy"),
        g("G5 RMSE force outside tolerance", "G5", DEVIATES + ":comparability=partly_comparable suspiciously_better=False", run_dir=ko_rmse("ko_aumgo", 0.22, 200.0), references=ok_refs, reference_id="G5-aumgo-4g-rmse-force"),
        g("G5 RMSE dataset mismatch", "G5", REFUSED + ":dataset", run_dir=ko_rmse("ko_ag3", 1.4, 33.0), references=ok_refs, reference_id="G5-nacl-4g-rmse-force"),
        g("G5 RMSE unverified reference", "G5", REFUSED + ":reference unverified: comparison skipped", run_dir=ko_rmse("ko_nacl", 0.5, 33.0), references=unver, reference_id="G5-nacl-4g-rmse-energy"),
        g("G6 GAFF recomputed", "G6", PASS, freesolv_file=db, reference_id="G6-gaff-recomputed"),
        g("G6 GAFF stored numbers differ", "G6", FAIL, run_dir=gnn(1.0, True), freesolv_file=db, reference_id="G6-gaff-recomputed", loader=_loader),
        g("G6 GAFF wrong file", "G6", REFUSED + ":expected 642", freesolv_file=short, reference_id="G6-gaff-recomputed"),
        g("G6 GNN in band", "G6", PASS, run_dir=gnn(1.2), references=ok_refs, reference_id="G6-gnn-moleculenet-random"),
        g("G6 GNN outside band", "G6", DEVIATES + ":comparability=partly_comparable", run_dir=gnn(5.0), references=ok_refs, reference_id="G6-gnn-moleculenet-random"),
        g("G6 GNN band unverified", "G6", REFUSED + ":reference unverified: comparison skipped", run_dir=gnn(1.2), references=unver, reference_id="G6-gnn-moleculenet-random"),
        g("G7 no regression", "G7", PASS, run_dir=mace(10.1, 20.1), baseline_metrics=base),
        g("G7 regression", "G7", FAIL, run_dir=mace(10.0, 25.0), baseline_metrics=base),
        g("G7 missing provenance", "G7", REFUSED + ":no provenance block", run_dir=mace(10.0, 20.0, None), baseline_metrics=base),
    ]


def _stored(root: str, tamper: bool) -> dict:
    """GAFF numbers for the run's test split under the selftest loader, optionally with a wrong RMSE."""
    from baselines.evaluation.gaff_column import gaff_column_metrics

    rows, split = _loader("random", 0, os.path.join(root, "database.txt"))
    true = gaff_column_metrics(rows, list(split.test))
    return {**true, "gaff_rmse_kcal_per_mol": true["gaff_rmse_kcal_per_mol"] + 1.0} if tamper else true


def _evidence(result: dict) -> str:
    checks = [f"comparability={c.get('comparability')} suspiciously_better={c.get('suspiciously_better')} blocks={c['blocks_production']}" for c in result["checks"]]
    return json.dumps([result["reasons"], [c["reasons"] for c in result["checks"]], checks])


def run_selftest() -> int:
    failures = 0
    with tempfile.TemporaryDirectory() as root:
        for name, gate_id, expected, kw in _cases(root):
            kw = dict(kw)
            run_dir = kw.pop("run_dir", None)
            result = gate.run_gate(gate_id, run_dir, **kw)
            verdict, _, why = expected.partition(":")
            needles = why.split() if verdict == DEVIATES else [why]
            blocks = verdict == FAIL or (verdict == REFUSED and "unverified" not in why)
            good = (result["verdict"] == verdict and result["exit_code"] == EXIT_CODES[verdict] and all(w in _evidence(result) for w in needles)
                    and result["blocks_production"] == blocks)
            failures += not good
            print(f"{'ok  ' if good else 'BAD '} {name:40s} expected {expected:8s} got {result['verdict']} {result['reasons'] or [c['reasons'] for c in result['checks']]}"[:200])
    print(f"selftest: {'PASS' if not failures else 'FAIL'} ({failures} unexpected verdicts)")
    return 1 if failures else 0
