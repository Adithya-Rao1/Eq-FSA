"""G6 GAFF check: recompute FreeSolv's bundled GAFF MAE and RMSE from the database file and compare with an independent formula and with a run's stored numbers."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from baselines.evaluation.gaff_column import gaff_column_metrics
from baselines.repro.checks import rules
from baselines.repro.checks.runs import GateError, Run
from baselines.repro.checks.rules import FAIL, PASS, REFUSED

N_MOLECULES = 642
KEYS = ("gaff_mae_kcal_per_mol", "gaff_rmse_kcal_per_mol", "gaff_mae_meV", "gaff_rmse_meV")


def read_database(path: str) -> list:
    """Rows of FreeSolv's database.txt with the experimental (column 4) and calculated (column 6) free energy in kcal/mol."""
    rows = []
    with open(path) as f:
        for line in f:
            fields = [x.strip() for x in line.rstrip("\n").split(";")]
            if not line.startswith("#") and len(fields) >= 10:
                rows.append(SimpleNamespace(exp_dG=float(fields[3]), gaff_calc_dG=float(fields[5]), smiles=fields[1]))
    return rows


def independent_metrics(rows: list) -> dict:
    err = np.array([r.gaff_calc_dG - r.exp_dG for r in rows])
    return {"n_structures": int(err.size), "gaff_mae_kcal_per_mol": float(np.mean(np.abs(err))), "gaff_rmse_kcal_per_mol": float(np.sqrt(np.mean(err ** 2)))}


def default_loader(kind: str, seed: int, path: str):
    from baselines.datasets import freesolv_splits

    try:
        return freesolv_splits.load_freesolv_split(kind, seed, path)
    except ImportError as e:
        raise GateError(f"the run's split needs the FreeSolv loader (rdkit and stage_1 on the path): {e}") from None


def stored_for_run(run: Run, path: str, loader) -> dict:
    """gaff_column_metrics over the run's own test split, as the solvation head computes it."""
    recs, split = loader(run.metrics.get("split_kind", "random"), int(run.metrics.get("seed") or 0), path)
    return gaff_column_metrics(recs, list(split.test))


def _agree(a: dict, b: dict, keys, rel: float) -> list[str]:
    bad = []
    for k in keys:
        if k not in a or k not in b:
            bad.append(f"{k} is missing")
        elif not math.isclose(a[k], b[k], rel_tol=rel, abs_tol=0.0):
            bad.append(f"{k}: {a[k]!r} vs {b[k]!r}")
    return bad


def gaff_check(ref: dict, freesolv_file: str | None, run: Run | None, tolerance: dict, loader=default_loader) -> dict:
    refusals = rules.reference_refusals(ref, need_value=False)
    if not freesolv_file:
        refusals.append("G6 GAFF needs --freesolv-file")
    check = rules.base_check(ref["id"], refusals, ref, rule={"kind": "recomputed exactly", "file": freesolv_file}, tolerance=rules.tolerance_block(tolerance))
    if refusals:
        return check
    rows = read_database(freesolv_file)
    mine, theirs = gaff_column_metrics(rows), independent_metrics(rows)
    if len(rows) != N_MOLECULES:
        return {**check, "status": REFUSED, "reasons": [f"the file holds {theirs['n_structures']} rows, expected {N_MOLECULES} (FreeSolv v0.52)"]}
    bad = _agree(mine, theirs, KEYS[:2], tolerance["value"])
    out = {**check, "recomputed": {k: mine[k] for k in ("n_structures", *KEYS)}, "independent": theirs}
    if run is not None:
        if run.refusals:
            return {**out, "status": REFUSED, "reasons": [f"run: {r}" for r in run.refusals]}
        stored = run.metrics.get("gaff_column_test")
        if not isinstance(stored, dict):
            return {**out, "status": REFUSED, "reasons": ["the run's metrics.json has no gaff_column_test block"]}
        again = stored_for_run(run, freesolv_file, loader)
        bad += [f"stored vs recomputed on the run's test split: {m}" for m in _agree(stored, again, KEYS, tolerance["value"])]
        if stored.get("n_structures") != again["n_structures"]:
            bad.append(f"stored n_structures {stored.get('n_structures')} vs recomputed {again['n_structures']}")
        out["stored"] = stored
    return {**out, "status": FAIL if bad else PASS, "reasons": bad}
