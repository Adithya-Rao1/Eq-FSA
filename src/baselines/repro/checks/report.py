"""Gate report assembly: overall verdict, JSON file and Markdown summary."""
from __future__ import annotations

import json
import math
import os

from baselines.repro.checks.rules import FAIL, PASS, REFUSED

EXIT_CODES = {PASS: 0, FAIL: 1, "ERROR": 2, REFUSED: 3}


def overall(checks: list[dict], run_refusals: list[str]) -> str:
    statuses = [c["status"] for c in checks]
    if run_refusals or not checks or REFUSED in statuses:
        return REFUSED
    return FAIL if FAIL in statuses else PASS


def build(gate: str, runs: dict, checks: list[dict], run_refusals: list[str], warnings: list[str]) -> dict:
    verdict = overall(checks, run_refusals)
    reasons = list(run_refusals)
    if not checks and not run_refusals:
        reasons.append(f"no reference of {gate} applies to this run")
    return {"gate": gate, "verdict": verdict, "exit_code": EXIT_CODES[verdict], "reasons": reasons, "warnings": warnings,
            "runs": runs, "checks": checks, "tolerances_unconfirmed": sorted({c["reference_id"] for c in checks if c.get("tolerance", {}).get("kind") != "none"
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
