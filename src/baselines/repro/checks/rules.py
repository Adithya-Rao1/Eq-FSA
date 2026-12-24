"""Pass rules: band around a reference value, explicit band, exact match of two evaluations, paired LR vs SR, and no regression; a miss is DEVIATES, except same-computation checks (FAIL)."""
from __future__ import annotations

import math
import re

from baselines.repro.checks import reasons, tolerances
from baselines.repro.checks.runs import Run
from baselines.repro.checks.specs import FORCE, G7_KEYS, Spec
from baselines.repro.checks.units import UnitError, convert, unit_of_key

PASS, FAIL, REFUSED, DEVIATES = "PASS", "FAIL", "REFUSED", "DEVIATES"
UNVERIFIED_NOTE = "reference unverified: comparison skipped"
UNVERIFIED_RE = re.compile(r"^reference \S+ has ")
EXACT_KEYS = ("energy_mae_meV_per_atom", "energy_rmse_meV_per_atom", "force_mae_meV_per_A", "force_rmse_meV_per_A")


def tolerance_block(tolerance: dict) -> dict:
    return {**tolerance, "confirmed": tolerances.confirmed(tolerance), "default_used": tolerance.get("source") in ("plan_default", "proposed")}


def identity_refusals(run: Run, spec: Spec, role: str = "run") -> list[str]:
    out = []
    if spec.models and run.model not in spec.models:
        out.append(f"{role} model {run.model!r} is not one of {list(spec.models)}")
    if not spec.matches_dataset(run.dataset):
        out.append(f"{role} dataset {run.dataset!r} does not match {spec.dataset!r}")
    if not spec.matches_split(run.split):
        out.append(f"{role} split {run.split!r} does not match {spec.split!r}")
    return out


def reference_refusals(ref: dict, need_value: bool = True) -> list[str]:
    out = []
    if ref.get("verified") is not True:
        out.append(f"reference {ref.get('id')} has verified: {ref.get('verified')}")
    if need_value and not isinstance(ref.get("value"), (int, float)):
        out.append(f"reference {ref.get('id')} has no numeric value (value_kind: {ref.get('value_kind')})")
    return out


def measure(run: Run, spec: Spec, unit: str) -> dict:
    """The run's metric converted to `unit`; KeyError when the metric is absent, UnitError when no conversion exists."""
    section = run.metrics.get(spec.section) or {}
    if spec.charge is not None:
        key = "force_mae_meV_per_A_by_charge" if spec.key == FORCE else "energy_mae_meV_by_charge"
        raw_unit = unit_of_key(key.removesuffix("_by_charge"))
        raw = (section.get(key) or {}).get(spec.charge)
        label = f"{spec.section}.{key}[{spec.charge}]"
    else:
        key, raw = spec.key, section.get(spec.key)
        raw_unit = unit_of_key(key)
        label = f"{spec.section}.{key}"
    if not isinstance(raw, (int, float)) or isinstance(raw, bool):
        raise KeyError(f"{label} is missing from the run")
    if not math.isfinite(raw):
        raise KeyError(f"{label} is not finite")
    return {"key": label, "raw": raw, "raw_unit": raw_unit, "value": convert(float(raw), raw_unit, unit, spec.n_atoms), "unit": unit}


def base_check(ref_id: str, refusals: list, reference: dict | None = None, **fields) -> dict:
    ref = {k: reference.get(k) for k in ("value", "unit", "verified", "quantity", "model", "dataset")} if reference else None
    kind = "reference_unverified" if refusals and all(UNVERIFIED_RE.match(r) for r in refusals) else "integrity"
    return {"reference_id": ref_id, "status": REFUSED if refusals else None, "reasons": [*refusals, *([UNVERIFIED_NOTE] if kind != "integrity" else [])],
            "refusal_kind": kind if refusals else None, "reference": ref, **fields}


def deviates(check: dict, refs: list[dict], gate: str, measured: float, reference: float, why: list[str], **kw) -> dict:
    return {**check, "status": DEVIATES, "reasons": why, **reasons.describe(refs, gate, measured, reference, **kw)}


def _measured_or_refusal(check: dict, run: Run, spec: Spec, unit: str):
    try:
        return measure(run, spec, unit), None
    except KeyError as e:
        return None, {**check, "status": REFUSED, "reasons": [str(e.args[0])]}


def within(ref: dict, spec: Spec, run: Run, tolerance: dict) -> dict:
    refusals = reference_refusals(ref) + identity_refusals(run, spec)
    check = base_check(ref["id"], refusals, ref, rule={"kind": "within", "metric": spec.key}, tolerance=tolerance_block(tolerance))
    if refusals:
        return check
    m, refused = _measured_or_refusal(check, run, spec, ref["unit"])
    if refused:
        return refused
    r = float(ref["value"])
    allowed = max(tolerance["value"] * abs(r), tolerance.get("floor", 0.0)) if tolerance["kind"] == "rel" else tolerance["value"]
    dev = m["value"] - r
    ok = abs(dev) <= allowed
    done = {**check, "status": PASS, "measured": m, "deviation": {"abs": dev, "rel": dev / r if r else None, "allowed_abs": allowed}, "reasons": []}
    if ok:
        return done
    return {**done, **deviates(check, [ref], ref["gate"], m["value"], r, [f"|{m['value']:.6g} - {r:.6g}| = {abs(dev):.6g} exceeds {allowed:.6g} {ref['unit']}"])}


def band(ref: dict, spec: Spec, run: Run, tolerance: dict) -> dict:
    refusals = reference_refusals(ref, need_value=False) + identity_refusals(run, spec)
    check = base_check(ref["id"], refusals, ref, rule={"kind": "band", "metric": spec.key}, tolerance=tolerance_block(tolerance))
    if refusals:
        return check
    m, refused = _measured_or_refusal(check, run, spec, ref["unit"])
    if refused:
        return refused
    v, lo, hi = m["value"], tolerance["lo"], tolerance["hi"]
    if lo <= v <= hi:
        return {**check, "status": PASS, "measured": m, "deviation": None, "reasons": []}
    edge = lo if v < lo else hi
    why = [f"{v:.6g} {ref['unit']} is outside the band [{lo}, {hi}]"]
    return {**check, "measured": m, "deviation": {"abs": v - edge, "rel": (v - edge) / edge, "edge": edge}, **deviates(check, [ref], ref["gate"], v, edge, why, better_ratio=1.0)}


def compare_keys(run: Run, other: Run, keys) -> list[dict]:
    rows = []
    for key in keys:
        a, b = run.test.get(key), other.test.get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            rows.append({"key": f"test.{key}", "unit": unit_of_key(key), "run": float(a), "other": float(b)})
    return rows


def _rel(run_value: float, other: float) -> float:
    if other:
        return (run_value - other) / other
    return 0.0 if run_value == other else math.inf


def exact(ref: dict, spec: Spec, run: Run, ref_run: Run, tolerance: dict, label: str) -> dict:
    refusals = reference_refusals(ref, need_value=False) + identity_refusals(run, spec)
    if ref_run.dataset != run.dataset:
        refusals.append(f"reference metrics dataset {ref_run.dataset!r} differs from the run dataset {run.dataset!r}")
    refusals += [f"reference metrics: {r}" for r in ref_run.refusals]
    if label == "retrain" and run.dataset == "e2a_dimers" and run.metrics.get("energy_scale") != "binding":
        refusals.append("dimer runs train on the total energy: score them on the binding scale first (python -m baselines.repro.dimer_binding) and pass that metrics.json as --run-dir")
    check = base_check(ref["id"], refusals, ref, rule={"kind": f"exact ({label})", "metric": spec.key}, tolerance=tolerance_block(tolerance),
                       reference_metrics=ref_run.summary())
    if refusals:
        return check
    rows = compare_keys(run, ref_run, EXACT_KEYS)
    if not {"test.energy_mae_meV_per_atom", f"test.{FORCE}"} <= {r["key"] for r in rows}:
        return {**check, "status": REFUSED, "reasons": ["both metrics files need test energy_mae_meV_per_atom and force_mae_meV_per_A"]}
    bad = []
    for row in rows:
        row["rel_dev"] = _rel(row["run"], row["other"])
        if abs(row["rel_dev"]) > tolerance["value"]:
            bad.append(f"{row['key']}: run {row['run']:.8g} vs reference {row['other']:.8g} (rel {row['rel_dev']:.3g} > {tolerance['value']:g})")
    if not bad:
        return {**check, "status": PASS, "compared": rows, "reasons": []}
    if label == "eval":
        return {**check, "status": FAIL, "compared": rows, "reasons": bad}
    worst = max(rows, key=lambda r: abs(r["rel_dev"]))
    return {**check, "compared": rows, "deviation": {"key": worst["key"], "rel": worst["rel_dev"]}, **deviates(check, [ref], ref["gate"], worst["run"], worst["other"], bad)}


def regression(run: Run, base: Run, tolerance: dict, spec: Spec) -> dict:
    refusals = identity_refusals(run, spec) + [f"baseline: {r}" for r in base.refusals]
    refusals += [f"run {f} {getattr(run, f)!r} differs from baseline {f} {getattr(base, f)!r}" for f in ("model", "dataset", "split") if getattr(run, f) != getattr(base, f)]
    check = base_check("G7-baseline", refusals, None, rule={"kind": "no regression", "metrics": list(G7_KEYS)}, tolerance=tolerance_block(tolerance), baseline=base.summary())
    if refusals:
        return check
    rows = compare_keys(run, base, G7_KEYS)
    if not rows:
        return {**check, "status": REFUSED, "reasons": ["no common test MAE key in the run and the baseline"]}
    bad = []
    for row in rows:
        row["rel_dev"] = _rel(row["run"], row["other"])
        if row["rel_dev"] > tolerance["value"]:
            bad.append(f"{row['key']}: {row['run']:.6g} vs baseline {row['other']:.6g} {row['unit']} (+{row['rel_dev']:.2%} > {tolerance['value']:.2%})")
    return {**check, "status": FAIL if bad else PASS, "compared": rows, "reasons": bad}


def paired(lr_ref: dict, sr_ref: dict, lr_spec: Spec, sr_spec: Spec, lr: Run, sr: Run, tolerance: dict, ratio_factor: float | None) -> dict:
    refusals = reference_refusals(lr_ref) + reference_refusals(sr_ref) + identity_refusals(lr, lr_spec, "LR run") + identity_refusals(sr, sr_spec, "SR run")
    refusals += [f"LR {f} {getattr(lr, f)!r} differs from SR {f} {getattr(sr, f)!r}" for f in ("dataset", "split") if getattr(lr, f) != getattr(sr, f)]
    rule = {"kind": "LR force MAE below SR force MAE", "metric": lr_spec.key, "ratio_factor": ratio_factor}
    check = base_check(f"{lr_ref['id']}+{sr_ref['id']}", refusals, None, rule=rule, tolerance=tolerance_block(tolerance))
    if refusals:
        return check
    m_lr, refused = _measured_or_refusal(check, lr, lr_spec, lr_ref["unit"])
    m_sr, refused_sr = _measured_or_refusal(check, sr, sr_spec, sr_ref["unit"])
    if refused or refused_sr:
        return refused or refused_sr
    if m_lr["unit"] != m_sr["unit"]:
        raise UnitError(f"LR unit {m_lr['unit']} and SR unit {m_sr['unit']} differ")
    ratio = m_sr["value"] / m_lr["value"] if m_lr["value"] else math.inf
    ref_ratio = sr_ref["value"] / lr_ref["value"]
    reasons = [] if m_lr["value"] < m_sr["value"] else [f"LR {m_lr['value']:.6g} is not below SR {m_sr['value']:.6g} {m_lr['unit']}"]
    if ratio_factor is not None and not (1 / ratio_factor <= ratio / ref_ratio <= ratio_factor):
        reasons.append(f"SR/LR ratio {ratio:.4g} is not within a factor {ratio_factor:g} of the reference ratio {ref_ratio:.4g}")
    out = {**check, "status": PASS, "measured": {"lr": m_lr, "sr": m_sr, "sr_over_lr": ratio}, "reasons": [],
           "reference": {"lr": lr_ref["value"], "sr": sr_ref["value"], "sr_over_lr": ref_ratio, "unit": lr_ref["unit"], "role": "context only"}}
    if not reasons:
        return out
    lr_beats = m_lr["value"] < m_sr["value"]
    args = (m_lr["value"], m_sr["value"]) if not lr_beats else (ratio, ref_ratio)
    return {**out, **deviates(check, [lr_ref, sr_ref], "G4", *args, reasons, lower_is_better=not lr_beats)}
