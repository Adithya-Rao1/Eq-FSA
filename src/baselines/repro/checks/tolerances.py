"""Tolerances of the gates. Only the rules PLAN_WAVES gives (G3, G4, G6 GAFF, G7) have a default; the rest are proposals the user must confirm."""
from __future__ import annotations

import json

import yaml

CONFIRMED_SOURCES = ("user", "verified", "references.yaml")


def tol(kind: str, source: str, reason: str, **fields) -> dict:
    return {"kind": kind, "source": source, "reason": reason, **fields}


G1 = tol("rel", "proposed", "published values are mean +/- std over three runs with two significant digits; 15% is about two std for SchNet "
         "(14 +/- 1 meV) and the floor keeps a sub-meV band meaningless for PaiNN", value=0.15, floor=1.0)
G2 = tol("rel", "proposed", "rMD17 aspirin errors vary by tens of percent between recipes and seeds; our hyperparameters are not the paper's", value=0.25)
G5 = tol("rel", "proposed", "Table 1 entries are on DFT-optimized structures, the RMSE entries on the paper's own test split; ours is a random 90/10 test set and per-charge force errors are not resolved", value=0.5)
DEFAULTS = {
    "G1-schnet-qm9-u0": G1,
    "G1-painn-qm9-u0": G1,
    "G2-mace-rmd17-aspirin-energy": G2, "G2-mace-rmd17-aspirin-force": G2,
    "G2-nequip-rmd17-aspirin-energy": G2, "G2-nequip-rmd17-aspirin-force": G2,
    "G3-les-shipped-checkpoints": tol("rel", "plan_default", "PLAN: evaluation matches exactly; float32 forward passes on different GPUs differ near 1e-7 relative", value=1e-6),
    "G3-les-shipped-checkpoints:retrain": tol("rel", "proposed", "PLAN gives no number for 'retrain within tolerance'", value=0.25),
    "G4": tol("none", "plan_default", "latest decisions: pass when LR beats SR on force MAE; the RSA magnitude is context only"),
    "G5": G5,
    "G6-gaff-recomputed": tol("rel", "plan_default", "PLAN: recomputed exactly; the sums are float64 over 642 rows", value=1e-9),
    "G6-gnn-moleculenet-random": tol("band", "proposed", "lower bound near the 0.6 kcal/mol default experimental uncertainty of FreeSolv v0.52, upper bound a loose GNN level; "
                                     "MoleculeNet Table 8 gives random-split GNN test RMSE 1.15 to 1.63 kcal/mol, inside the band", lo=0.6, hi=2.0),
    "G7": tol("rel", "proposed", "measured rerun noise: PaiNN on rMD17 aspirin energy MAE has a 1.7% coefficient of variation (range 5.2%), so identical code must pass; 5% is about 3 sd", value=0.05),
}
USER_TUNABLE = ("G1", "G2", "G3 retrain", "G5", "G6 GNN band", "G7 threshold")


def load_overrides(path: str | None) -> dict:
    if not path:
        return {}
    with open(path) as f:
        data = json.load(f) if path.endswith(".json") else yaml.safe_load(f)
    return {k: {**v, "source": "user"} for k, v in data.items()}


def resolve(ref_id: str, gate: str, reference: dict | None, overrides: dict, variant: str = "") -> dict:
    """Precedence: user override file, a `tolerance` field in references.yaml, then the defaults above (the entry id, then the gate id)."""
    for key in (f"{ref_id}:{variant}" if variant else None, ref_id, gate):
        if key and key in overrides:
            return dict(overrides[key])
    if reference and isinstance(reference.get("tolerance"), dict):
        return {"source": "references.yaml", **reference["tolerance"]}
    for key in (f"{ref_id}:{variant}" if variant else None, ref_id, gate):
        if key and key in DEFAULTS:
            return dict(DEFAULTS[key])
    raise KeyError(f"no tolerance for {ref_id}")


def confirmed(tolerance: dict) -> bool:
    return tolerance.get("source") in CONFIRMED_SOURCES
