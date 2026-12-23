"""Gate report assembly: overall verdict, whether it blocks production, JSON file and Markdown summary."""
from __future__ import annotations

import json
import math
import os

from baselines.repro.checks.rules import DEVIATES, FAIL, PASS, REFUSED

EXIT_CODES = {PASS: 0, FAIL: 1, "ERROR": 2, REFUSED: 3, DEVIATES: 4}
POLICY = "A deviation never removes a model/dataset pair from the queue; read possible_reasons, decide, and record the decision."


def blocks_production(check: dict) -> bool:
    """FAIL and integrity refusals block; DEVIATES, PASS and refusals about the reference or the tolerance do not."""
    return check["status"] == FAIL or (check["status"] == REFUSED and check.get("refusal_kind") in (None, "integrity"))


def overall(checks: list[dict], run_refusals: list[str]) -> str:
    statuses = [c["status"] for c in checks]
    if run_refusals or not checks:
        return REFUSED
    if FAIL in statuses:
        return FAIL
    if any(c["status"] == REFUSED and blocks_production(c) for c in checks):
        return REFUSED
    for status in (DEVIATES, REFUSED):
        if status in statuses:
            return status
    return PASS


def build(gate: str, runs: dict, checks: list[dict], run_refusals: list[str], warnings: list[str]) -> dict:
    checks = [{**c, "blocks_production": blocks_production(c)} for c in checks]
    verdict = overall(checks, run_refusals)
    reasons = list(run_refusals)
    deviations = [c for c in checks if c["status"] == DEVIATES]
    if not checks and not run_refusals:
        reasons.append(f"no reference of {gate} applies to this run")
    possible = list(dict.fromkeys(r for c in deviations for r in c["possible_reasons"]))
    return {"gate": gate, "verdict": verdict, "exit_code": EXIT_CODES[verdict], "blocks_production": bool(run_refusals or not checks or any(c["blocks_production"] for c in checks)),
            "reasons": reasons, "warnings": warnings, "runs": runs, "checks": checks,
            "deviation_policy": POLICY if deviations else None, "possible_reasons": possible,
            "suspiciously_better": [c["reference_id"] for c in deviations if c["suspiciously_better"]], "tolerances_unconfirmed": sorted({c["reference_id"] for c in checks if c.get("tolerance", {}).get("kind") != "none"
                                                                              and not c.get("tolerance", {}).get("confirmed", True)})}


def _fmt(x) -> str:
    return f"{x:.6g}" if isinstance(x, float) else str(x)


def markdown(report: dict) -> str:
    lines = [f"# Gate {report['gate']}: {report['verdict']}", ""]
    for key, run in report["runs"].items():
        if run:
            lines.append(f"- {key}: model {run['model']}, dataset {run['dataset']}, split {run['split']}, git {run['git_sha']} (dirty: {run['git_dirty']}), "
                         f"image {run['image_digest']}, data {run['data_checksum']}")
    lines += [f"- {r}" for r in report["reasons"]]
    lines += [f"- warning: {w}" for w in report["warnings"]]
    if report["checks"]:
        lines += ["", "| Reference | Verdict | Reference value | Measured | Tolerance (source) | Detail |", "|---|---|---|---|---|---|"]
    for c in report["checks"]:
        ref, m, t = c.get("reference") or {}, c.get("measured") or {}, c.get("tolerance") or {}
        ref_text = f"{_fmt(ref['value'])} {ref.get('unit', '')}" if "value" in ref and ref["value"] is not None else (f"context {ref.get('sr_over_lr', '')}" if ref else "")
        meas = f"{_fmt(m['value'])} {m.get('unit', '')}" if "value" in m else ("LR %s, SR %s %s" % (_fmt(m["lr"]["value"]), _fmt(m["sr"]["value"]), m["lr"]["unit"]) if "lr" in m else "")
        tol = f"{t.get('kind', '')} {t.get('value', t.get('lo', ''))} ({t.get('source', '')}{', default used' if t.get('default_used') else ''})" if t else ""
        lines.append(f"| {c['reference_id']} | {c['status']} | {ref_text} | {meas} | {tol} | {'; '.join(c['reasons'])} |")
    for c in (c for c in report["checks"] if c["status"] == DEVIATES):
        lines += ["", f"Deviation {c['reference_id']}: {c['direction']} than the reference, ratio {_fmt(c['ratio'])}, comparability {c['comparability']} ({c['comparability_note']})"]
        lines += (["- SUSPICIOUSLY BETTER than the reference: check for leakage or a bug first"] if c["suspiciously_better"] else []) + [f"- {r}" for r in c["possible_reasons"]]
    if report.get("deviation_policy"):
        lines += ["", report["deviation_policy"]]
    if report["tolerances_unconfirmed"]:
        lines += ["", "Tolerance not confirmed by the user for: " + ", ".join(report["tolerances_unconfirmed"])]
    return "\n".join(lines) + "\n"


def clean(node):
    if isinstance(node, dict):
        return {k: clean(v) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [clean(v) for v in node]
    return str(node) if isinstance(node, float) and not math.isfinite(node) else node


def write(report: dict, out: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(clean(report), f, indent=1, allow_nan=False, default=str)
    md = os.path.splitext(out)[0] + ".md"
    with open(md, "w") as f:
        f.write(markdown(report))
    return md
