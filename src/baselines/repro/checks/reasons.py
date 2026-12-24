"""Why a measured value can miss a reference without anything being wrong: per-gate causes, per-entry caveats and a comparability class for every DEVIATES report."""
from __future__ import annotations

from pathlib import Path

import yaml

COMPARABILITY = Path(__file__).resolve().parents[1] / "comparability.yaml"
CLASSES = ("comparable", "partly_comparable", "apples_to_oranges")
SUSPICIOUS_RATIO = 0.5  # proposed: an error below half the reference

GATE_REASONS = {
    "G1": ["our training recipe (epochs, learning rate schedule, batch size) differs from the paper's", "one seed here against a mean of several in the paper"],
    "G2": ["our hyperparameters are not the paper's", "one split and one seed here against an average in the paper"],
    "G3": ["retrain mode: a new fit with our seed and optimizer settings, not the run behind the shipped checkpoint"],
    "G4": ["receptive field, layer count and unpublished hyperparameters differ from the paper's", "our test set is a different, smaller carve of the file"],
    "G5": ["Table 1 entries: the reference is on DFT-optimized structures and ours on a random test split", "RMSE entries: the paper's test split is not the same as ours", "our force MAE pools both charge states", "the paper's hyperparameters and charge-training stage are not reproduced"],
    "G6": ["the test set is small, so the metric has a large sampling noise", "placeholder hyperparameters of our solvation head"],
}
WORSE = ["training budget shorter than the reference's (epochs, early stopping)", "hyperparameters not tuned for this data set",
         "the reference value is hard to reproduce or the entry is unverified: check its notes before trusting the miss"]
BETTER = ["the reference itself may be a weak or untuned number rather than a ceiling", "an easier test set than the reference's (different split or structures)"]
SUSPICIOUS = ["much better than the reference: check for leakage between train and test, a duplicated or shared frame, an evaluator that scores a different quantity, "
              "or a unit or reference-energy convention that changes the error"]


def load_comparability(path: str | None = None) -> dict:
    with open(path or COMPARABILITY) as f:
        return yaml.safe_load(f)["entries"]


def attach(refs: dict, entries: dict) -> dict:
    """Copy the sidecar fields into each reference entry (a missing entry is marked unclassified, never guessed)."""
    for rid, ref in refs.items():
        e = entries.get(rid) or {}
        ref["comparability"] = e.get("comparability", "unclassified")
        ref["comparability_note"] = e.get("comparability_note", "no entry in comparability.yaml")
        ref["caveats"] = list(e.get("caveats") or [])
    return refs


def _least_comparable(refs: list[dict]) -> dict:
    rank = {c: i for i, c in enumerate(CLASSES)}
    return max(refs, key=lambda r: rank.get(r.get("comparability"), len(CLASSES)))


def describe(refs: list[dict], gate: str, measured: float, reference: float, lower_is_better: bool = True, better_ratio: float = SUSPICIOUS_RATIO) -> dict:
    """Numbers and reasons for one miss; `reference` is the value the measurement is judged against (a band edge, the SR error, a stored evaluation)."""
    q = (measured / reference if lower_is_better else reference / measured) if reference and measured else None
    direction = "n/a" if q is None else ("better" if q < 1 else "worse")
    suspicious = q is not None and q < better_ratio and direction == "better"
    pick = _least_comparable(refs)
    reasons = list(SUSPICIOUS if suspicious else [])
    reasons += GATE_REASONS.get(gate, []) + [c for r in refs for c in r.get("caveats", [])]
    reasons += BETTER if direction == "better" else WORSE
    if pick.get("comparability") == "apples_to_oranges":
        reasons.insert(0, "the comparison is apples-to-oranges: run it as our own experiment applied to this domain")
    return {"comparability": pick.get("comparability"), "comparability_note": pick.get("comparability_note"), "ratio": measured / reference if reference else None,
            "direction": direction, "suspiciously_better": suspicious, "possible_reasons": list(dict.fromkeys(reasons))}
